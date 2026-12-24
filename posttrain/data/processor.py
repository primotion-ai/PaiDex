"""Local production processor or fully offline tiny tokenizer/vision processor."""

from transformers import (
    AutoProcessor,
    PreTrainedTokenizerFast,
    Qwen2VLImageProcessor,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)
from tokenizers import Tokenizer, models, pre_tokenizers


def tiny_processor():
    # Test vocabulary only; never used for actual 4B training.
    vocab = {"<pad>": 0, "<unk>": 1, "<|im_end|>": 2, "<|im_start|>": 3}
    for i in range(4, 300):
        vocab[f"w{i}"] = i
    vocab.update(
        {
            "<|image_pad|>": 300,
            "<|video_pad|>": 301,
            "<|vision_start|>": 302,
            "<|vision_end|>": 303,
            "user": 304,
            "assistant": 305,
            "Instruction": 306,
            "Describe": 307,
            "Predict": 308,
            "current": 309,
            "subtask": 310,
            ".": 311,
        }
    )
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        pad_token="<pad>",
        unk_token="<unk>",
        eos_token="<|im_end|>",
        additional_special_tokens=[
            "<|im_start|>",
            "<|image_pad|>",
            "<|video_pad|>",
            "<|vision_start|>",
            "<|vision_end|>",
        ],
    )
    template = """{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\\n' }}{% for content in message['content'] %}{% if content['type'] == 'image' %}{{ '<|vision_start|><|image_pad|><|vision_end|>' }}{% elif content['type'] == 'text' %}{{ content['text'] }}{% endif %}{% endfor %}{{ '<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"""
    image = Qwen2VLImageProcessor(
        patch_size=8,
        temporal_patch_size=2,
        merge_size=2,
        size={"shortest_edge": 256, "longest_edge": 1024},
    )
    return Qwen3VLProcessor(
        image_processor=image,
        tokenizer=tok,
        video_processor=Qwen3VLVideoProcessor(),
        chat_template=template,
    )


def build_processor(config):
    if config.get("tiny"):
        return tiny_processor()
    return AutoProcessor.from_pretrained(
        config["local_model_path"], local_files_only=True
    )
