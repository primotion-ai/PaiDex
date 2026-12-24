"""Balance tasks across a configurable global batch."""
import numpy as np
from posttrain.adapters.bench2dex.mt_data import SEED
from posttrain.adapters.bench2dex.settings import OPENING


def opening_slots(rank, step, world, local):
    """Rotate one opening sample per 32 global draws, carrying fractional quotas."""
    total = world * local
    quota = ((step + 1) * total) // 32 - (step * total) // 32
    base, extra = divmod(quota, world)
    count = base + int((rank + step) % world < extra)
    return {(step // 2 + i) % local for i in range(count)}


class RankBatches:
    def __init__(self, data, start, stop, rank, accum, world, local_batch):
        sizes=data.sizes
        self.bounds=[np.r_[0,ds.ends] for ds in data.parts]
        assert len(sizes) == 26 and 0 <= rank < world and accum == 1 and local_batch > 0
        self.world, self.local = world, local_batch
        self.total = world * local_batch
        self.sizes, self.start, self.stop, self.rank = sizes, start * accum, stop * accum, rank

    def __iter__(self):
        used = [self.total * (self.start // 26)] * 26
        decks = {}
        for step in range(self.start // 26 * 26, self.stop):
            cycle, pos = divmod(step, 26)
            order = np.random.default_rng([SEED, cycle, 101]).permutation(26)
            tasks = order[(pos * self.total + np.arange(self.total)) % 26]
            np.random.default_rng([SEED, step, 102]).shuffle(tasks)
            batch = []
            slots = opening_slots(self.rank, step, self.world, self.local)
            for idx, task in enumerate(tasks.tolist()):
                epoch, cursor = divmod(used[task], self.sizes[task])
                if step >= self.start and idx // self.local == self.rank:
                    if task not in decks or decks[task][0] != epoch:
                        rng = np.random.default_rng([SEED, task, epoch, 103])
                        decks[task] = (epoch, rng.permutation(self.sizes[task]))
                    local = int(decks[task][1][cursor])
                    if idx % self.local in slots:
                        rng = np.random.default_rng([SEED, step, idx, 104])
                        ends = self.bounds[task]
                        ep = int(rng.integers(len(ends)-1))
                        local = int(rng.integers(ends[ep], min(ends[ep+1], ends[ep]+OPENING)))
                    batch.append((task, local))
                used[task] += 1
            if step >= self.start:
                yield batch
