"""Aggregate microbatches before reporting one optimizer update's local timings."""
import torch
import os,json
from pathlib import Path
_DIAGNOSTIC_UPDATE_INDEX = 0
from paidex_pretrain.models.stage_timing import elapsed_components


class UpdateTiming:
    phase_names = ('data_wait', 'forward', 'backward', 'optimizer_and_clip')
    component_names = ('phoenix_encoder', 'phoenix_projector', 'qwen_vision_encoder',
                       'qwen_language_model', 'action_expert')
    stage_names = ('qwen', 'subtask_head', 'discrete_head', 'mot')

    def __init__(self):
        self.started = None
        self.microbatches = 0
        self.phases = [0.] * 4
        self.components = [0.] * 5
        self.stages = [0.] * 4
        self.peak_allocated = self.peak_reserved = 0.
        self.wall = 0.

    def begin(self, started):
        if self.started is None:
            self.started = started

    def add(self, phases, result, ended, peak_allocated, peak_reserved):
        self.microbatches += 1
        self.phases = [a+b for a, b in zip(self.phases, phases)]
        components = elapsed_components(result.get('forward_component_events'))
        self.components = [a+components.get(k, 0.) for a, k in zip(self.components, self.component_names)]
        events = result.get('forward_stage_events', [])
        if len(events) == 5:
            self.stages = [value+a.elapsed_time(b)/1000 for value, a, b in zip(self.stages, events, events[1:])]
        self.wall = ended-self.started
        self.peak_allocated = max(self.peak_allocated, peak_allocated)
        self.peak_reserved = max(self.peak_reserved, peak_reserved)

    def finish(self, accelerator):
        values = torch.tensor([self.phases + self.components + self.stages +
                               [self.wall, self.peak_allocated, self.peak_reserved]],
                              device=accelerator.device, dtype=torch.float64)
        ranks = accelerator.gather(values).cpu()
        maximum = ranks.max(0).values.tolist()
        report = {
            'timing_seconds_rank_max': dict(zip(self.phase_names, maximum[:4])),
            'forward_components_seconds_rank_max': dict(zip(self.component_names, maximum[4:9])),
            'forward_seconds_rank_max': dict(zip(self.stage_names, maximum[9:13])),
            'step_wall_seconds_rank_max': maximum[13],
            'peak_allocated_gib': maximum[14], 'peak_reserved_gib': maximum[15],
            'peak_allocated_gib_by_rank': ranks[:, 14].tolist(),
            'peak_reserved_gib_by_rank': ranks[:, 15].tolist(),
            'timing_microbatches_per_update': self.microbatches,
        }
        global _DIAGNOSTIC_UPDATE_INDEX
        _DIAGNOSTIC_UPDATE_INDEX += 1
        directory = os.environ.get('PAIDEX_RANK_TIMING_DIR')
        if directory and accelerator.is_main_process and _DIAGNOSTIC_UPDATE_INDEX <= 100:
            path = Path(directory)
            path.mkdir(parents=True, exist_ok=True)
            with (path/'all-rank-updates.jsonl').open('a') as stream:
                stream.write(json.dumps({'update':_DIAGNOSTIC_UPDATE_INDEX,
                    'columns':list(self.phase_names)+list(self.component_names)+list(self.stage_names)+['wall','peak_allocated_gib','peak_reserved_gib'],
                    'ranks':ranks.tolist()})+'\n')
        self.__init__()
        return report
