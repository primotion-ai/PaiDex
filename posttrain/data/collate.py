"""One multimodal sequence, with aligned causal subtask-only labels."""

import hashlib
import json

import torch

from .augmentation import OpenPIAugmentation


def messages(sample, answer=False, condition=False, without_subtask=False):
    content = [{"type": "image", "image": image} for image in sample["images"]]
    content.append(
        {
            "type": "text",
            "text": f"Instruction: {sample['instruction']}\n"
            + (
                "Predict the future hand actions."
                if without_subtask
                else "Describe the current subtask."
            ),
        }
    )
    result = [{"role": "user", "content": content}]
    if without_subtask:
        return result
    if answer or condition:
        result.append(
            {
                "role": "assistant",
                "content": [{"type": "text", "text": sample["subtask"]}],
            }
        )
    if condition:
        result.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Predict the future hand actions for this subtask.",
                    }
                ],
            }
        )
    return result


class MultimodalCollator:
    def __init__(
        self, processor, subtask_dropout=0.0, seed=42, epoch=0, augmentation=None, supervise_subtask=True, max_text_tokens=None
    ):
        if not 0 <= subtask_dropout <= 1:
            raise ValueError("subtask_dropout must be in [0,1]")
        self.max_text_tokens = max_text_tokens
        if max_text_tokens is not None and supervise_subtask:
            raise ValueError("Text budget currently requires subtask supervision disabled")
        self.subtask_dropout = subtask_dropout
        self.supervise_subtask = supervise_subtask
        self.seed, self.epoch = seed, epoch
        self.augmentation = OpenPIAugmentation(augmentation or {}, seed)
        self.processor = processor
        processor.tokenizer.padding_side = "right"

    def keep_subtask(self, sample):
        # Stateless Bernoulli per sample/epoch: stable across workers and resume.
        label = sample.get("subtask")
        if not isinstance(label, str) or not label.strip():
            return False
        if self.subtask_dropout == 0:
            return True
        if self.subtask_dropout == 1:
            return False
        key = json.dumps(
            [
                self.seed,
                self.epoch,
                str(sample.get("package", "")),
                sample.get("timestamp", 0),
                sample["instruction"],
            ],
            ensure_ascii=False,
        )
        value = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2**64
        return value >= self.subtask_dropout

    def encode(self, samples, kind):
        if kind == "conditioned":
            options = (
                {"enable_thinking": False}
                if "enable_thinking" in str(self.processor.chat_template)
                else {}
            )
            rendered = []
            for sample in samples:
                retained = sample.get("_keep_subtask", True) and bool(sample.get("subtask"))
                # Render the supervised assistant turn FIRST. Qwen's template
                # otherwise removes its thinking preamble when a user follows.
                conversation = messages(
                    sample, answer=retained, without_subtask=not retained
                )
                text = self.processor.apply_chat_template(
                    conversation, tokenize=False, add_generation_prompt=False, **options
                )
                if retained:
                    request = messages(sample, condition=True)[-1]
                    text += self.processor.apply_chat_template(
                        [request],
                        tokenize=False,
                        add_generation_prompt=False,
                        **options,
                    )
                if getattr(self,"max_text_tokens",None) is not None:
                    from .text_budget import render_with_text_budget
                    text=render_with_text_budget(self.processor,sample,self.max_text_tokens)
                rendered.append(text)
            encoded = self.processor(
                text=rendered,
                images=[s["images"] for s in samples],
                padding=True,
                return_tensors="pt",
                add_special_tokens=False,
            )
            if getattr(self,"max_text_tokens",None) is not None:
                from .text_budget import visual_token_ids
                valid=encoded['attention_mask'].bool().clone()
                for token in visual_token_ids(self.processor):valid &= encoded['input_ids'].ne(token)
                if (valid.sum(-1)>self.max_text_tokens).any():raise ValueError('Expanded text exceeds token limit')
            return encoded
        return self.processor.apply_chat_template(
            [
                messages(
                    s,
                    answer=kind == "text",
                    condition=kind == "conditioned",
                    without_subtask=kind == "actions_without_subtask"
                    or (kind == "conditioned" and not s.get("_keep_subtask", True)),
                )
                for s in samples
            ],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"padding": True},
            add_generation_prompt=kind == "prefix",
            **(
                {"enable_thinking": False}
                if "enable_thinking" in str(self.processor.chat_template)
                else {}
            ),
        )

    def token_ids(self, sample, kind):
        # Render/tokenize only: no second vision preprocessing for LM boundaries.
        options = (
            {"enable_thinking": False}
            if "enable_thinking" in str(self.processor.chat_template)
            else {}
        )
        rendered = self.processor.apply_chat_template(
            messages(sample, answer=kind == "text"),
            tokenize=False,
            add_generation_prompt=kind == "prefix",
            **options,
        )
        return self.processor.tokenizer(rendered, add_special_tokens=False)["input_ids"]

    def expanded_end(self, expected, actual):
        # apply_chat_template expands one image placeholder into grid-dependent
        # tokens. Compare every nonimage token and consume the actual image run.
        image_token = self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        position = 0
        for token in expected:
            if position >= len(actual) or actual[position] != token:
                raise ValueError(
                    "Subtask sequence is not an exact prefix of action condition"
                )
            position += 1
            if token == image_token:
                while position < len(actual) and actual[position] == image_token:
                    position += 1
        return position

    def __call__(self, samples):
        samples = [self.augmentation(sample, self.epoch) for sample in samples]
        from .head_motion import KEYS
        head = {}
        if any(k in s for s in samples for k in KEYS):
            if not all(k in s for s in samples for k in KEYS):
                raise ValueError('Mixed or incomplete head-motion samples in batch')
            head = {k: torch.stack([s[k] for s in samples]) for k in KEYS}
        keep = torch.tensor([self.keep_subtask(s) for s in samples], dtype=torch.bool)
        conditioned = self.encode(
            [
                {**s, "_keep_subtask": retained}
                for s, retained in zip(samples, keep.tolist())
            ],
            "conditioned",
        )
        labels = torch.full_like(conditioned["input_ids"], -100)
        prefixes, answers = [], []
        for i, retained in enumerate(keep.tolist()):
            if not retained or not self.supervise_subtask:
                continue
            prompt = self.token_ids(samples[i], "prefix")
            answer = self.token_ids(samples[i], "text")
            if answer[: len(prompt)] != prompt:
                raise ValueError(
                    "Chat template prompt is not a prefix of subtask answer"
                )
            actual = conditioned["input_ids"][
                i, : int(conditioned["attention_mask"][i].sum())
            ].tolist()
            start, end = (
                self.expanded_end(prompt, actual),
                self.expanded_end(answer, actual),
            )
            labels[i, start:end] = conditioned["input_ids"][i, start:end]
            prefixes.append(actual[:start])
            answers.append(actual[:end])

        def token_metadata(rows):
            return (
                dict(
                    self.processor.tokenizer.pad(
                        {"input_ids": rows}, padding=True, return_tensors="pt"
                    )
                )
                if rows
                else {}
            )

        return {
            **head,
            **({k:torch.stack([s[k] for s in samples]) for k in ('rvq_absolute','rvq_anchor','rvq_hand_mask')}
               if 'rvq_absolute' in samples[0] else {}),
            # Token-only metadata for diagnostics. Neither is forwarded separately.
            "prefix": token_metadata(prefixes),
            "text": token_metadata(answers),
            "conditioned": dict(conditioned),
            "text_labels": labels,
            "subtask_keep": keep,
            "subtask_available": torch.tensor([
                isinstance(s.get("subtask"), str) and bool(s["subtask"].strip())
                for s in samples
            ], dtype=torch.bool),
            **{
                k: torch.stack([s[k] for s in samples])
                for k in ("action", "action_mask", "state")
            },
        }
