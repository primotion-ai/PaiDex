"""Fixed-window teacher-forced subtask CE without action-head evaluation."""

import torch


class SubtaskValidation:
    def __init__(self, dataset, collator, accelerator, indices, config):
        self.dataset, self.collator, self.accelerator = dataset, collator, accelerator
        self.indices = list(indices)
        self.batch_size = int(config.get('batch_size', 4))
        if self.batch_size < 1 or not self.indices:
            raise ValueError('Invalid subtask loss validation configuration')

    @torch.no_grad()
    def evaluate(self, model):
        accelerator = self.accelerator
        policy = accelerator.unwrap_model(model)
        device = accelerator.device
        training = policy.training
        policy.eval()
        # Sum token CE and token count, so each labeled token has equal weight.
        totals = torch.zeros(2, dtype=torch.float64, device=device)
        error = None
        try:
            selected = self.indices[accelerator.process_index::accelerator.num_processes]
            with torch.inference_mode(), torch.autocast(
                device.type, dtype=torch.bfloat16,
                enabled=device.type == 'cuda' and accelerator.mixed_precision == 'bf16',
            ):
                for start in range(0, len(selected), self.batch_size):
                    samples = [self.dataset[index] for index in selected[start:start + self.batch_size]]
                    samples = [sample for sample in samples
                               if isinstance(sample.get('subtask'), str) and sample['subtask'].strip()]
                    if not samples:
                        continue
                    batch = self.collator(samples)
                    conditioned = {key: value.to(device) for key, value in batch['conditioned'].items()}
                    labels = batch['text_labels'].to(device)
                    token_count = labels[:, 1:].ne(-100).sum()
                    if not token_count.item():
                        continue
                    loss = policy.subtask_validation_ce(conditioned, labels)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite validation subtask CE')
                    totals[0] += loss.double() * token_count
                    totals[1] += token_count
        except Exception as exc:
            error = exc
        finally:
            policy.train(training)
        failed = accelerator.reduce(torch.tensor([int(error is not None)], device=device), reduction='sum').item()
        if failed:
            raise RuntimeError(f'Subtask CE validation failed on {int(failed)} ranks; local error: {error}') from error
        totals = accelerator.reduce(totals, reduction='sum')
        if not totals[1].item():
            raise ValueError('No labeled subtask tokens in fixed validation sample')
        return float(totals[0] / totals[1])
