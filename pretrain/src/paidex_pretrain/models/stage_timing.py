"""CUDA forward events scoped to the original pass, excluding backward replay."""
from contextlib import contextmanager
import torch


@contextmanager
def module_events(modules, output):
    handles = []
    if output is not None:
        for name, module in modules.items():
            if module is None:
                continue
            pending = []
            def before(_module, _args, pending=pending):
                event = torch.cuda.Event(enable_timing=True)
                event.record()
                pending.append(event)
            def after(_module, _args, _result, name=name, pending=pending):
                event = torch.cuda.Event(enable_timing=True)
                event.record()
                output.setdefault(name, []).append((pending.pop(), event))
            handles.extend((module.register_forward_pre_hook(before), module.register_forward_hook(after)))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def elapsed_components(events):
    """Call after synchronization; return seconds, summed over module invocations."""
    return {key: sum(start.elapsed_time(end)/1000 for start, end in pairs)
            for key, pairs in (events or {}).items()}
