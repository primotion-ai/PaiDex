"""Select Qwen activation checkpoint layers without changing trainability."""


def configure_qwen_checkpointing(backbone, config):
    keys = ('qwen_checkpoint_text_layers', 'qwen_checkpoint_vision_layers')
    enabled = config.get('gradient_checkpointing', False)
    if not enabled:
        if any(key in config for key in keys):
            raise ValueError('Qwen layer selections require gradient_checkpointing=true')
        return None

    groups = (backbone.model.language_model.layers, backbone.model.visual.blocks)
    selections = []
    for key, layers in zip(keys, groups):
        indices = config.get(key, list(range(len(layers))))
        if (not isinstance(indices, list)
                or any(type(i) is not int or not 0 <= i < len(layers) for i in indices)
                or len(set(indices)) != len(indices)):
            raise ValueError(f'{key} must be a list of unique layer indices in [0, {len(layers)})')
        selections.append(indices)
    if not any(selections):
        raise ValueError('Select at least one Qwen checkpoint layer or disable gradient_checkpointing')

    # Initialize the native non-reentrant checkpoint function on every block,
    # then disable unselected blocks. Never change requires_grad or detach inputs.
    backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    for layers, indices in zip(groups, selections):
        selected = set(indices)
        for index, layer in enumerate(layers):
            layer.gradient_checkpointing = index in selected
    backbone.model.language_model.gradient_checkpointing = bool(selections[0])
    backbone.model.visual.gradient_checkpointing = bool(selections[1])
    return dict(zip(keys, selections))
