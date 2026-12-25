"""Read and validate the frozen benchmark before inference or scoring."""

import argparse
import json
import re
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "pretrain" / "src"))
from paidex_pretrain.data.joint58_frame import decode_absolute, observation_anchor

MANIFEST_SHA256 = "650bdfecd504b754d937b0b8cb19ab6c79bf77864b9b45c209b7cd0d31bece8a"


def verify(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path.name}")


class Dataset:
    def __init__(self, root, check_images=True):
        self.root = Path(root)
        manifest = self.root / "manifest.json"
        verify(manifest, MANIFEST_SHA256)
        self.meta = json.loads(manifest.read_text())
        for name, digest in self.meta["sha256"].items():
            verify(self.root / name, digest)
        self.policy = json.loads((self.root / "policy.json").read_text())
        self.pairs = list(
            map(
                json.loads,
                (self.root / "pairs.jsonl").read_text(encoding="utf-8").splitlines(),
            )
        )
        with np.load(self.root / "inputs.npz", allow_pickle=False) as data:
            self.anchors = data["anchor_camera"]
            self.states = data["state_absolute"]
        if self.anchors.shape != (1000, 2, 21, 3) or self.states.shape != (1000, 58):
            raise ValueError("Inconsistent hand inputs")
        if Counter(p["factor"] for p in self.pairs) != {"hand": 500, "target": 500}:
            raise ValueError("Expected 500 pairs per factor")
        seen = set()
        for i, pair in enumerate(self.pairs):
            key = pair["observation_id"]
            if (
                key in seen
                or not re.fullmatch(r"[a-zA-Z0-9_-]+", key)
                or pair["input_index"] != i
            ):
                raise ValueError(f"Invalid observation at index {i}")
            seen.add(key)
            if check_images:
                verify(self.root / pair["image"], pair["source"]["image_sha256"])
        np.testing.assert_allclose(
            observation_anchor(self.anchors), self.states, rtol=1e-8, atol=1e-9
        )

    def baselines(self):
        return decode_absolute(self.anchors, self.states[:, None, :])[:, 0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    ds = Dataset(parser.parse_args().data)
    print(f"Verified {len(ds.pairs)} images, 2,000 instructions and all hand inputs.")
