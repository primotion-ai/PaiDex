"""Bound action conditions by shortening text before multimodal encoding."""

from .data.collate import messages


def limit_condition_samples(processor, samples, max_tokens, image_tokens=196):
    """Keep images and chat/action markers; trim task details before subtasks.

    The limit includes image tokens. Source annotations and action tensors are
    untouched, and samples already within the budget retain their exact text.
    """
    tokenizer = processor.tokenizer
    options = ({"enable_thinking": False}
               if "enable_thinking" in str(processor.chat_template) else {})

    def render(sample):
        retained = sample.get('_keep_subtask', True) and bool(sample.get('subtask'))
        text = processor.apply_chat_template(
            messages(sample, answer=retained, without_subtask=not retained),
            tokenize=False, add_generation_prompt=False, **options,
        )
        if retained:
            text += processor.apply_chat_template(
                [messages(sample, condition=True)[-1]],
                tokenize=False, add_generation_prompt=False, **options,
            )
        # Match one current-frame 14x14 visual grid without processing RGB.
        return text.replace('<|image_pad|>', '<|image_pad|>' * image_tokens)

    def length(sample):
        return len(tokenizer(render(sample), add_special_tokens=False)['input_ids'])

    ids = tokenizer([render(s) for s in samples], add_special_tokens=False,
                    padding=False, truncation=False)['input_ids']
    result = []
    for original, tokens in zip(samples, ids):
        if len(tokens) <= max_tokens:
            result.append(original)
            continue
        sample = dict(original)
        size = len(tokens)
        heading, separator, details = sample['instruction'].partition('\nDetails: ')
        fields = [('instruction', heading + separator, details)] if separator else []
        fields.append(('instruction', '', sample['instruction']))
        if sample.get('_keep_subtask', True) and sample.get('subtask'):
            fields.append(('subtask', '', sample['subtask']))
        for key, prefix, text in fields:
            if size <= max_tokens:
                break
            if key == 'instruction' and not prefix:
                text = sample['instruction']
            field_ids = tokenizer(text, add_special_tokens=False)['input_ids']
            keep = len(field_ids)
            while size > max_tokens and keep:
                keep = max(0, keep - max(1, size - max_tokens))
                shortened = tokenizer.decode(
                    field_ids[:keep], skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                ).rstrip('\ufffd')
                sample[key] = prefix + shortened
                size = length(sample)
        if size > max_tokens:
            raise ValueError('Condition limit cannot fit the image and action/chat markers')
        result.append(sample)
    return result
