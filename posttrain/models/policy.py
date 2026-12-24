import math
import torch
from torch import nn
from .mot import MoTActionHead
from .losses import ActionQuantizer, masked_ce, masked_mse, joint58_group_mse


class PaidexPolicy(nn.Module):
    def __init__(
        self,
        backbone,
        action_dim=126,
        horizon=30,
        bins=256,
        mot_width=1024,
        mot_layers=36,
        mot_heads=8,
        loss_weights=None,
        state_dim=None,
        flow_repeats=1,
        checkpoint_flow_repeats=False,
        flow_parallel_samples=1,
        action_expert="alternating_last_layer_v1",
        compute_discrete_loss=True,
        compute_subtask_loss=True,
        use_state=True,
        action_group_loss_weights=None,
        mot_final_norm="none",
        head_motion_conditioning=False,
        head_motion_fps=30.,
        head_prediction=False,
        phoenix=None,
        joint58_rvq=None, continuous_state_token=None,
        head_normalization=None,
        action_flow_schedule="legacy_beta",
    ):
        super().__init__()
        if action_flow_schedule not in ("legacy_beta", "touchwam_shift5_1000", "pi05_noise_beta"): raise ValueError(action_flow_schedule)
        self.action_flow_schedule = action_flow_schedule
        self.compute_discrete_loss = bool(compute_discrete_loss)
        self.compute_subtask_loss = bool(compute_subtask_loss)
        self.head_prediction = bool(head_prediction)
        from posttrain.data.head_normalization import HeadNormalizer
        self.head_normalizer = HeadNormalizer(head_normalization) if head_normalization is not None else None
        if self.head_prediction and (action_dim != 67 or head_motion_conditioning
                or compute_discrete_loss or compute_subtask_loss or action_expert != 'original_joint_prefix_v1'
                or action_group_loss_weights != {'xyz':1.,'rotation':1.,'joint':1.}):
            raise ValueError('Head prediction requires joint67, equal hand groups, no head condition or auxiliary losses')
        self.action_group_loss_weights = action_group_loss_weights
        if action_group_loss_weights is not None:
            if (action_dim != (67 if self.head_prediction else 58) or set(action_group_loss_weights) != {"xyz", "rotation", "joint"}
                    or any(not math.isfinite(float(weight)) or float(weight) <= 0
                           for weight in action_group_loss_weights.values())):
                raise ValueError("Joint58 group loss requires positive XYZ, rotation and joint weights")
            self.action_group_loss_weights = {key: float(action_group_loss_weights[key])
                                              for key in ("xyz", "rotation", "joint")}
        self.use_state = bool(use_state)
        self.head_motion_conditioning = bool(head_motion_conditioning)
        self.head_motion_fps = float(head_motion_fps)
        if self.head_motion_conditioning and (action_expert != 'original_joint_prefix_v1'
                or self.compute_discrete_loss or not math.isfinite(self.head_motion_fps) or self.head_motion_fps <= 0):
            raise ValueError('Head conditioning requires original MoT, action-only heads and positive FPS')
        if not self.use_state and (action_expert != "original_joint_prefix_v1" or self.compute_discrete_loss):
            raise ValueError("use_state=false requires original MoT with compute_discrete_loss=false")
        self.backbone = backbone
        config = backbone.config.text_config
        self.phoenix_config = dict(phoenix or {})
        self.phoenix_encoder = None
        self.phoenix_projector = None
        if self.phoenix_config.get('enabled'):
            if self.compute_subtask_loss or self.compute_discrete_loss or action_expert != 'original_joint_prefix_v1':
                raise ValueError('Phoenix variant requires original MoT and action flow loss only')
            from .phoenix import FrozenPhoenixEncoder, build_projector
            if self.phoenix_config.get('checkpoint_format') in ('mae_pretrain','mae_longseq','mae_ig3b','vjepa_image','vggt_aggregator'):
                from .external_visual import FrozenExternalEncoder as FrozenPhoenixEncoder
            self.phoenix_encoder = FrozenPhoenixEncoder(self.phoenix_config)
            if self.phoenix_config.get('fusion_type') == 'channel_concat_merger':
                from .phoenix_channelconcat import install_channel_concat_merger
                install_channel_concat_merger(backbone,phoenix_width=self.phoenix_config.get('feature_width',1024))
            else:
                self.phoenix_projector = build_projector(config.hidden_size)
        self.action_expert = action_expert
        if action_expert == "original_joint_prefix_v1":
            from .mot_original import MoTActionHead as Expert
            self.memory_indices = [i + 1 for i, kind in enumerate(config.layer_types)
                                   if kind == "full_attention"]
            if not self.memory_indices:
                raise ValueError("Original MoT requires full_attention memories")
        elif action_expert == "alternating_last_layer_v1":
            Expert = MoTActionHead
        else:
            raise ValueError(f"Unknown action expert: {action_expert}")
        if mot_final_norm != "none" and action_expert != "original_joint_prefix_v1":
            raise ValueError("mot_final_norm requires original_joint_prefix_v1")
        expert_options = {"use_state": self.use_state, "final_norm": mot_final_norm} if action_expert == "original_joint_prefix_v1" else {}
        if self.head_motion_conditioning:
            expert_options.update(head_motion_conditioning=True, horizon=horizon)
        self.action_head = Expert(
            action_dim, config.hidden_size, mot_width, mot_layers, mot_heads, state_dim,
            **expert_options,
        )
        # Parallel query decoder for discretized future coordinates, with no target actions in its input.
        self.discrete_queries = nn.Parameter(
            torch.randn(horizon, config.hidden_size) * 0.02
        )
        self.discrete_attention = nn.MultiheadAttention(
            config.hidden_size, config.num_attention_heads, batch_first=True
        )
        self.discrete_state = nn.Sequential(
            nn.Linear(state_dim or action_dim, config.hidden_size),
            nn.GELU(),
            nn.Linear(config.hidden_size, config.hidden_size),
        )
        self.discrete_out = nn.Linear(config.hidden_size, action_dim * bins)
        self.quantizer = ActionQuantizer(bins)
        # Preserve checkpoint keys, but exclude disabled discrete parameters from
        # optimizer state and gradient synchronization. lm_head may share weights
        # with backbone embeddings, so never freeze it for disabled LM supervision.
        if not self.compute_discrete_loss:
            self.discrete_queries.requires_grad_(False)
            for module in (self.discrete_attention, self.discrete_state, self.discrete_out):
                module.requires_grad_(False)
        self.action_dim, self.horizon, self.bins = action_dim, horizon, bins
        if not isinstance(flow_repeats, int) or flow_repeats < 1:
            raise ValueError('flow_repeats must be a positive integer')
        if not isinstance(flow_parallel_samples, int) or flow_parallel_samples < 1:
            raise ValueError("flow_parallel_samples must be positive")
        self.flow_parallel_samples = flow_parallel_samples
        self.flow_repeats = flow_repeats
        self.checkpoint_flow_repeats = checkpoint_flow_repeats
        self.loss_weights = loss_weights or {
            "discrete": 1.0,
            "action": 1.0,
            "subtask": 1.0,
        }
        if set(self.loss_weights) != {"discrete", "action", "subtask"} or any(
            v < 0 for v in self.loss_weights.values()
        ):
            raise ValueError("Exactly three nonnegative loss weights are required")
        self.observation_width = state_dim
        self.vlm_state_projector = None
        self.joint58_rvq = None
        self.continuous_prefix_only=bool((joint58_rvq or {}).get('continuous_prefix_only',False))
        self.train_rvq_aux=bool((joint58_rvq or {}).get('auxiliary_loss_enabled',True))
        if joint58_rvq and joint58_rvq.get('enabled'):
            if self.compute_discrete_loss or self.compute_subtask_loss:
                raise ValueError('RVQ auxiliary replaces the old coordinate discrete head')
            self.init_joint58_rvq(joint58_rvq)
            self.state_token = getattr(self.joint58_rvq,"state_token",None)
            if joint58_rvq.get('vlm_state_token'):
                if not getattr(self.joint58_rvq,'parallel_pairs',False) or state_dim!=58:
                    raise ValueError('VLM state token requires paired RVQ and absolute state58')
                self.vlm_state_projector = nn.Sequential(nn.Linear(58,config.hidden_size),nn.SiLU(),nn.Linear(config.hidden_size,config.hidden_size))
                norm=joint58_rvq['vlm_state_normalization']
                self.register_buffer('vlm_state_offset',torch.tensor(norm['offset'],dtype=torch.float32),persistent=False)
                self.register_buffer('vlm_state_scale',torch.tensor(norm['scale'],dtype=torch.float32),persistent=False)
                if self.vlm_state_offset.shape!=(58,) or self.vlm_state_scale.shape!=(58,) or not torch.isfinite(self.vlm_state_offset).all() or not torch.isfinite(self.vlm_state_scale).all() or not (self.vlm_state_scale>0).all():
                    raise ValueError('Invalid VLM state normalization')

        if continuous_state_token is not None:
            if self.joint58_rvq is not None or self.compute_discrete_loss or self.compute_subtask_loss or state_dim!=58:
                raise ValueError("State-only prefix requires continuous hand58 supervision")
            # Preserve the pretrained embedding shape for strict load. There is no action tokenizer.
            self.state_token = int(continuous_state_token["token_id"])
            self.continuous_prefix_only = True
            self.train_rvq_aux = False
            with torch.random.fork_rng(devices=[]):
                backbone.resize_token_embeddings(int(continuous_state_token["vocab_size"]),mean_resizing=False)
            self.vlm_state_projector = nn.Sequential(nn.Linear(58, config.hidden_size), nn.SiLU(),
                                                      nn.Linear(config.hidden_size, config.hidden_size))

    def init_joint58_rvq(self, config):
        from .joint58_rvq import Joint58RVQ
        if config.get('parallel_hands'):
            from .paired_wrist_rvq import PairedWristRVQ
            self.joint58_rvq = PairedWristRVQ(config, self.backbone)
        else:
            self.joint58_rvq = Joint58RVQ(config, self.backbone)

    def route(self, counts, state):
        if counts is not None:
            if sum(counts) != len(state):
                raise ValueError("Inconsistent routing counts")
            for bank in self.routing_banks():
                bank.counts = counts

    def add_vlm_state(self, inputs, state):
        if self.vlm_state_projector is None:return inputs
        if state is None or state.shape!=(len(inputs['input_ids']),self.observation_width) or not torch.isfinite(state).all():
            raise ValueError('VLM requires normalized observed state')
        if '_vlm_state_values' in inputs:return inputs
        ids=inputs['input_ids'];marker=ids.new_full((len(ids),1),self.state_token)
        out=dict(inputs,input_ids=torch.cat([ids,marker],1),attention_mask=torch.cat([inputs['attention_mask'],torch.ones_like(marker)],1),_vlm_state_values=state)
        if 'mm_token_type_ids' in out:out['mm_token_type_ids']=torch.cat([out['mm_token_type_ids'],torch.zeros_like(marker)],1)
        return out

    def normalized_state_from_anchor(self, anchor):
        if anchor.ndim==2 and anchor.shape[-1]==58:raw=anchor
        else:
            from posttrain.data.joint58_frame import observation_anchor
            raw=torch.as_tensor(observation_anchor(anchor.detach().float().cpu().numpy()),device=anchor.device,dtype=torch.float32)
        return (raw.float()-self.vlm_state_offset.float())/self.vlm_state_scale.float()

    def prepare_vlm_inputs(self, inputs):
        out=dict(inputs)
        if not self.continuous_prefix_only and self.joint58_rvq is not None and getattr(self.joint58_rvq,'parallel_pairs',False):
            out=self.joint58_rvq.prepare_inputs(self.backbone,out)
        if self.vlm_state_projector is not None:
            state=out.pop('_vlm_state_values',None)
            if state is None:raise ValueError('Missing VLM observation state token')
            mask=out['input_ids'].eq(self.state_token)
            if not torch.all(mask.sum(-1)==1):raise ValueError('Expected exactly one VLM state token')
            embed=out.get('inputs_embeds')
            if embed is None:embed=self.backbone.get_input_embeddings()(out['input_ids'])
            projected=self.vlm_state_projector(state.to(next(self.vlm_state_projector.parameters()).dtype)).to(embed.dtype)
            out['inputs_embeds']=torch.where(mask[...,None],projected[:,None],embed)
        return out

    def freeze_backbone_for_action_training(self):
        """Keep only the action expert trainable, including its input/output heads."""
        self.requires_grad_(False)
        self.action_head.requires_grad_(True)
        self._action_only_frozen_backbone = True
        self.backbone.eval()

    def train(self, mode=True):
        super().train(mode)
        if getattr(self, "_action_only_frozen_backbone", False):
            self.backbone.eval()
        return self

    def encode_prefix(self, inputs, component_events=None):
        # Keep FLA/BF16 packing identical between teacher-forced training and
        # expert-only inference. Fixed future placeholders cannot affect causal
        # prefix states, and are physically removed from returned expert memory.
        original_prefix_length = None
        if not self.continuous_prefix_only and self.joint58_rvq is not None and not (inputs['input_ids'] == self.joint58_rvq.start).any():
            original_prefix_length = inputs['input_ids'].shape[1]
            zeros = inputs['input_ids'].new_zeros((len(inputs['input_ids']),self.joint58_rvq.latents,self.joint58_rvq.levels))
            inputs = self.joint58_rvq.append(inputs,self.joint58_rvq.to_tokens(zeros)[:,:-1])
        # Conditioning includes observation/instruction and optionally completed subtask.
        # Future images and future actions never enter the prefix.
        from .stage_timing import module_events
        modules = {'phoenix_encoder': self.phoenix_encoder, 'phoenix_projector': (self.backbone.model.visual.merger if self.phoenix_config.get('fusion_type') == 'channel_concat_merger' else self.phoenix_projector),
                   'qwen_vision_encoder': self.backbone.model.visual,
                   'qwen_language_model': self.backbone.model.language_model}
        with module_events(modules, component_events), torch.set_grad_enabled(
            torch.is_grad_enabled() and not getattr(self, "_action_only_frozen_backbone", False)
        ), torch.profiler.record_function("paidex.vlm"):
            from contextlib import nullcontext
            feature_context = nullcontext()
            if self.phoenix_encoder is not None:
                if self.phoenix_config.get('fusion_type') == 'channel_concat_merger':
                    from .phoenix_channelconcat import prepare_channel_concat
                    inputs, features = prepare_channel_concat(self.backbone, self.phoenix_encoder, inputs)
                    feature_context = self.backbone.model.visual.merger.phoenix_context(features)
                else:
                    from .phoenix import project_phoenix_inputs
                    inputs = project_phoenix_inputs(self.backbone, self.phoenix_encoder, self.phoenix_projector, inputs)
            if not self.continuous_prefix_only and self.joint58_rvq is not None and (inputs['input_ids'] == self.joint58_rvq.start).any():
                inputs = dict(inputs, position_ids=self.joint58_rvq.position_ids(self.backbone, inputs))
            inputs = self.prepare_vlm_inputs(inputs)
            with feature_context:
                outputs = self.backbone.model(
                    **inputs, output_hidden_states=self.action_expert == "original_joint_prefix_v1", use_cache=False, return_dict=True
                )
        memories = ([outputs.hidden_states[i] for i in self.memory_indices]
                    if self.action_expert == "original_joint_prefix_v1" else [outputs.last_hidden_state])
        if original_prefix_length is not None:
            return outputs.last_hidden_state[:, :original_prefix_length], [m[:, :original_prefix_length] for m in memories]
        return outputs.last_hidden_state, memories

    def action_prefix_mask(self, inputs):
        """[B, 2, L]: image/video patches, then text/control tokens.

        Vision boundary markers belong to the visual group; padding is excluded.
        Missing modalities stay empty (no fallback to the other modality).
        """
        if self.action_expert == "original_joint_prefix_v1":
            return inputs["attention_mask"].bool()
        ids = inputs["input_ids"]
        valid = inputs["attention_mask"].bool()
        visual = torch.zeros_like(valid)
        for name in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"):
            token_id = getattr(self.backbone.config, name, None)
            if token_id is not None:
                visual |= ids.eq(token_id)
        return torch.stack((valid & visual, valid & ~visual), dim=1)

    def subtask_loss_from_hidden(self, hidden, conditioned, text_labels):
        if text_labels.shape != conditioned["input_ids"].shape:
            raise ValueError("Subtask labels must align with the joint condition sequence")
        labels = text_labels[:, 1:]
        valid = labels.ne(-100)
        if not valid.any():
            return hidden.new_zeros(())
        selected = hidden[:, :-1][valid]
        return masked_ce(self.backbone.lm_head(selected), labels[valid])

    @torch.no_grad()
    def subtask_validation_ce(self, conditioned, text_labels):
        # The same causal label positions as training, without action-head work
        # or the intermediate hidden states needed by the action expert.
        if self.phoenix_config.get('fusion_type') == 'channel_concat_merger':
            hidden, _ = self.encode_prefix(conditioned)
        else:
            hidden = self.backbone.model(
                **conditioned, output_hidden_states=False, use_cache=False, return_dict=True
            ).last_hidden_state
        return self.subtask_loss_from_hidden(hidden, conditioned, text_labels)

    def forward(
        self,
        prefix,
        conditioned,
        text,
        text_labels,
        action,
        action_mask,
        state,
        subtask_keep=None,
        subtask_available=None,
        measure_stages=False,
        head_motion=None,
        head_time=None,
        rvq_absolute=None, rvq_anchor=None, rvq_hand_mask=None, hand_counts=None,
    ):
        self.route(hand_counts, state)
        if action.shape[1:] != (self.horizon, self.action_dim):
            raise ValueError("Action shape disagrees with model horizon/action_dim")
        head_values = (head_motion, head_time)
        if self.head_motion_conditioning:
            if any(value is None for value in head_values):
                raise ValueError('Training requires complete head motion and time')
        elif any(value is not None for value in head_values):
            raise ValueError('Head conditions require head_motion_conditioning model config')
        if not self.use_state:
            state = None
        if not torch.isfinite(action).all() or (state is not None and not torch.isfinite(state).all()):
            raise ValueError("Actions and state must be finite after masking")
        # One backbone graph serves the enabled supervision branches.
        stage_events = []
        def mark_stage():
            if measure_stages and action.is_cuda:
                event = torch.cuda.Event(enable_timing=True)
                event.record(); stage_events.append(event)
        mark_stage()
        component_events = {} if measure_stages and action.is_cuda else None
        conditioned = self.add_vlm_state(conditioned, state)
        rvq_targets = rvq_valid = None
        if self.joint58_rvq is not None and self.train_rvq_aux:
            if any(v is None for v in (rvq_absolute, rvq_anchor, rvq_hand_mask)):
                raise ValueError('Training RVQ requires absolute58, state58 and hand validity')
            rvq_targets, rvq_valid = self.joint58_rvq.targets(rvq_absolute, rvq_anchor, rvq_hand_mask)
            augmented = self.joint58_rvq.append(conditioned, rvq_targets[:, :-1])
            hidden, memories = self.encode_prefix(augmented, component_events)
            prefix_length = conditioned['input_ids'].shape[1]
            # Physically exclude all teacher-forced action tokens from expert KV.
            memories = [m[:, :prefix_length] for m in memories]
        else:
            hidden, memories = self.encode_prefix(conditioned, component_events)
        mark_stage()
        subtask = action.new_zeros(())
        if self.compute_subtask_loss:
            subtask = self.subtask_loss_from_hidden(hidden, conditioned, text_labels)
        # Causal attention prevents the later action request from reaching label
        # prediction positions. Retained action heads see the completed label;
        # dropped samples have no label tokens anywhere in their condition.
        mark_stage()
        discrete = action.new_zeros(())
        logits = None
        if self.compute_discrete_loss:
            prefix_mask = conditioned["attention_mask"].bool()
            q = self.discrete_queries[None].expand(action.shape[0], -1, -1)
            q = q + self.discrete_state(state)[:, None]
            decoded, _ = self.discrete_attention(
                q, hidden, hidden, key_padding_mask=~prefix_mask, need_weights=False
            )
            logits = self.discrete_out(decoded).reshape(*action.shape, self.bins)
            discrete = masked_ce(logits, self.quantizer.encode(action), action_mask)
        mark_stage()
        if self.joint58_rvq is not None and self.train_rvq_aux:
            discrete = self.joint58_rvq.loss(hidden[:, -self.joint58_rvq.num_tokens:], rvq_targets, rvq_valid, self.backbone)
        modality_mask = self.action_prefix_mask(conditioned)
        flows = []
        unweighted_flows = []
        group_flows = ({key: [] for key in self.action_group_loss_weights}
                       if self.action_group_loss_weights is not None else None)
        if self.head_prediction:
            group_flows['head'] = []
            from .head_prediction import HEAD_METRIC_NAMES, head_pose_metrics
            head_scores = {key: [] for key in HEAD_METRIC_NAMES}
        batch_size = action.shape[0]
        for offset in range(0, self.flow_repeats, self.flow_parallel_samples):
            count = min(self.flow_parallel_samples, self.flow_repeats - offset)
            # Sample in original repeat order; group only the expert computation.
            noises, times, weights = [], [], []
            for _ in range(count):
                noises.append(torch.randn_like(action) * action_mask)
                if self.action_flow_schedule == "touchwam_shift5_1000":
                    from .touchwam_schedule import sample
                    tm, w = sample(batch_size, action.device, action.dtype)
                    times.append(tm)
                    weights.append(w)
                elif self.action_flow_schedule == "pi05_noise_beta":
                    beta = torch.distributions.Beta(1.5, 1.0).sample((batch_size,))
                    q = 0.001 + 0.999 * beta
                    times.append((1.0 - q).to(action.device, action.dtype))
                else:
                    times.append(torch.distributions.Beta(1.5, 1.0).sample((batch_size,))
                                 .to(action.device, action.dtype) * 0.999)
            sample_weights = torch.cat(weights) if weights else None
            noise, t = torch.cat(noises), torch.cat(times)
            expanded_action = action.repeat(count, 1, 1)
            expanded_mask = action_mask.repeat(count, 1, 1)
            expanded_state = state.repeat(count, 1) if state is not None else None
            expanded_memories = [m.repeat(count, 1, 1) for m in memories]
            expanded_prefix = modality_mask.repeat(count, *([1] * (modality_mask.ndim - 1)))
            noisy = ((1-t[:, None, None])*noise + t[:, None, None]*expanded_action) * expanded_mask
            from .stage_timing import module_events
            with module_events({'action_expert': self.action_head}, component_events), torch.profiler.record_function("paidex.flow"):
                inputs = (noisy, expanded_state, t, expanded_memories, expanded_prefix, expanded_mask)
                if self.head_motion_conditioning:
                    inputs += tuple(value.repeat(count, *([1]*(value.ndim-1))) for value in head_values)
                if self.checkpoint_flow_repeats and self.training and torch.is_grad_enabled():
                    from torch.utils.checkpoint import checkpoint
                    velocity = checkpoint(self.action_head, *inputs, use_reentrant=False, preserve_rng_state=False)
                else:
                    velocity = self.action_head(*inputs)
            # Preserve equal weight for every repeat even for a final partial group.
            if hand_counts is None:
                plain = masked_mse(velocity, expanded_action-noise, expanded_mask)
            else:
                plain = self.native_loss(velocity, expanded_action-noise, expanded_mask)
            unweighted_flows.append(plain.detach() * count)
            if group_flows is None:
                objective = plain if sample_weights is None else masked_mse(velocity, expanded_action-noise, expanded_mask, sample_weights)
            else:
                hand_slice = slice(0,58) if self.head_prediction else slice(None)
                raw_groups = joint58_group_mse(velocity[...,hand_slice], (expanded_action-noise)[...,hand_slice], expanded_mask[...,hand_slice])
                if self.head_prediction:
                    raw_groups['head'] = masked_mse(velocity[...,58:], (expanded_action-noise)[...,58:], expanded_mask[...,58:])
                for key in group_flows:
                    group_flows[key].append(raw_groups[key].detach() * count)
                objective_groups = raw_groups if sample_weights is None else joint58_group_mse(
                    velocity[...,hand_slice], (expanded_action-noise)[...,hand_slice], expanded_mask[...,hand_slice], sample_weights)
                objective = sum(self.action_group_loss_weights[key] * objective_groups[key]
                                for key in self.action_group_loss_weights) / sum(self.action_group_loss_weights.values())
                if self.head_prediction:
                    objective = .9*objective + .1*raw_groups['head']
                    with torch.no_grad():
                        estimate = noisy[...,58:].float() + (1-t[:,None,None].float())*velocity[...,58:].float()
                        metrics = head_pose_metrics(estimate,expanded_action[...,58:], normalizer=self.head_normalizer)
                        for key,value in metrics.items():head_scores[key].append(value.mean()*count)
            flows.append(objective * count)
        flow = torch.stack(flows).sum() / self.flow_repeats
        velocity = velocity[-batch_size:]
        mark_stage()
        losses = {"discrete": discrete, "action": flow, "subtask": subtask}
        total = self.loss_weights["action"] * flow
        if self.compute_discrete_loss or self.joint58_rvq is not None:
            total = total + self.loss_weights["discrete"] * discrete
        if self.compute_subtask_loss:
            total = total + self.loss_weights["subtask"] * subtask
        result = {
            "action_mse_unweighted": torch.stack(unweighted_flows).sum() / self.flow_repeats,
            "loss": total,
            "losses": losses,
            "discrete_logits": logits,
            "velocity": velocity,
            "forward_stage_events": stage_events,
            "forward_component_events": component_events,
        }
        if group_flows is not None:
            result["action_group_mse_unweighted"] = {
                key: torch.stack(group_flows[key]).sum() / self.flow_repeats
                for key in group_flows
            }
        if self.head_prediction:
            result['head_pose_metrics'] = {key:torch.stack(values).sum()/self.flow_repeats for key,values in head_scores.items()}
        return result

    @torch.no_grad()
    def predict_actions(self, prefix, state, action_mask=None, steps=10,
                        head_motion=None, head_time=None, hand_counts=None):
        self.route(hand_counts, state)
        if steps < 1:
            raise ValueError("steps must be positive")
        prefix = self.add_vlm_state(prefix, state)
        _, memories = self.encode_prefix(prefix)
        modality_mask = self.action_prefix_mask(prefix)
        if self.use_state:
            b, device, dtype = state.shape[0], state.device, state.dtype
        else:
            state = None
            b, device = prefix["input_ids"].shape[0], prefix["input_ids"].device
            dtype = next(self.action_head.parameters()).dtype
            if torch.is_autocast_enabled(device.type):
                dtype = torch.get_autocast_dtype(device.type)
        x = torch.randn(
            b, self.horizon, self.action_dim, device=device, dtype=dtype
        )
        mask = (
            torch.ones_like(x, dtype=torch.bool)
            if action_mask is None
            else action_mask.bool()
        )
        x *= mask
        head_inputs = ()
        if self.head_motion_conditioning:
            if head_motion is None:
                if head_time is not None:
                    raise ValueError('Supply a complete head condition or omit it for fixed-camera inference')
                head_motion = x.new_zeros(b, self.horizon, 9)
                head_time = torch.arange(1,self.horizon+1,device=device,dtype=dtype)[None].expand(b,-1)/self.head_motion_fps
            head_inputs = (head_motion, head_time)
        elif any(v is not None for v in (head_motion,head_time)):
            raise ValueError('Head conditions require head_motion_conditioning model config')
        from posttrain.flow import integrate
        return integrate(x, mask, steps, lambda z, t: self.action_head(
            z, state, t, memories, modality_mask, mask, *head_inputs))

    @torch.no_grad()
    def generate_subtask(self, prefix, max_new_tokens=128):
        forbidden = [
            self.backbone.config.image_token_id,
            self.backbone.config.video_token_id,
            self.backbone.config.vision_start_token_id,
            self.backbone.config.vision_end_token_id,
        ]
        return self.backbone.generate(
            **prefix,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            suppress_tokens=forbidden,
            pad_token_id=self.backbone.config.text_config.pad_token_id,
        )

    @torch.no_grad()
    @torch.no_grad()
    def predict_rvq(self, conditioned, anchor, seeds=None):
        if self.joint58_rvq is None: raise ValueError('RVQ branch disabled')
        if getattr(self.joint58_rvq,'parallel_pairs',False):
            return self.joint58_rvq.predict(self,conditioned,anchor,seeds)
        tokens = conditioned['input_ids'].new_empty((len(anchor), 0))
        generators = None if seeds is None else [torch.Generator(device=anchor.device).manual_seed(int(s)) for s in seeds]
        if generators is not None and len(generators) != len(anchor): raise ValueError('One seed per trajectory required')
        for slot in range(self.joint58_rvq.num_tokens):
            augmented = self.joint58_rvq.append(conditioned, tokens)
            hidden, _ = self.encode_prefix(augmented)
            # Constrained greedy generation: every slot has a known RVQ level.
            offset = self.joint58_rvq.base + (slot % self.joint58_rvq.levels)*self.joint58_rvq.size
            weight = self.backbone.lm_head.weight[offset:offset+self.joint58_rvq.size]
            logits = torch.nn.functional.linear(hidden[:, -1], weight)
            if generators is None:
                code = logits.argmax(-1, keepdim=True) + offset
            else:
                probabilities = logits.float().softmax(-1)
                code = torch.stack([torch.multinomial(p, 1, generator=g) for p,g in zip(probabilities,generators)]) + offset
            tokens = torch.cat((tokens, code), dim=1)
        return self.joint58_rvq.decode(tokens, anchor), tokens

    def predict_discrete(self, conditioned, state):
        hidden, _ = self.encode_prefix(conditioned)
        q = self.discrete_queries[None].expand(hidden.shape[0], -1, -1)
        q = q + self.discrete_state(state)[:, None]
        decoded, _ = self.discrete_attention(
            q,
            hidden,
            hidden,
            key_padding_mask=~conditioned["attention_mask"].bool(),
            need_weights=False,
        )
        logits = self.discrete_out(decoded).reshape(
            hidden.shape[0], self.horizon, self.action_dim, self.bins
        )
        return self.quantizer.decode(logits.argmax(-1))
