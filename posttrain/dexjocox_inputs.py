"""Use the original DexJoCo-X conditioned prompt with the native Qwen image encoder."""
from .condition_text_limit import limit_condition_samples
from .data.collate import MultimodalCollator


class DexJoCoXCollator(MultimodalCollator):
    def __init__(self, processor, max_tokens, image_count=1, image_size=448):
        super().__init__(processor, supervise_subtask=False)
        self.max_tokens = max_tokens
        self.image_count = image_count
        self.image_size = image_size

    def encode(self, samples, kind):
        if kind != 'conditioned' or any(len(sample['images']) != self.image_count for sample in samples):
            raise ValueError(f'Expected {self.image_count} current DexJoCo-X RGB images and the action-conditioned prompt')
        patch = self.processor.image_processor.patch_size * self.processor.image_processor.merge_size
        if self.image_count > 1 and any(im.size != (self.image_size, self.image_size) for s in samples for im in s["images"]):
            raise ValueError("Incorrect multiview input resolution")
        samples = limit_condition_samples(self.processor, samples, self.max_tokens, image_tokens=(self.image_size // patch) ** 2)
        return super().encode(samples, kind)
