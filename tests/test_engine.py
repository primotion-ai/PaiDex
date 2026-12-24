from pathlib import Path
import tempfile
import unittest
import torch
from safetensors import safe_open
from posttrain.flow import integrate, move
from posttrain.train import export, objective
from posttrain.adapters.handson.bridge import RankBatches
from posttrain.adapters.dexjocox.codec_io import codec, pack, unpack


class Engine(unittest.TestCase):
    def test_processor_batch(self):
        from collections import UserDict
        value = UserDict(input_ids=torch.tensor([1]), nested=[(torch.ones(1), "rgb")])
        result = move(dict(conditioned=value, hand_counts=[1, 0]), "meta")
        self.assertEqual(result["conditioned"]["input_ids"].device.type, "meta")
        self.assertEqual(result["conditioned"]["nested"][0][0].device.type, "meta")
        self.assertEqual(result["hand_counts"], [1, 0])
        self.assertEqual(value["input_ids"].device.type, "cpu")

    def test_flow(self):
        x = torch.zeros(2, 32, 4)
        mask = torch.ones_like(x, dtype=torch.bool)
        mask[..., -1] = False
        result = integrate(x, mask, 5, lambda z, t: torch.ones_like(z))
        torch.testing.assert_close(result, mask.float())

    def test_optimizer_and_export(self):
        model = torch.nn.Linear(4, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        inputs = torch.ones(2, 4)
        def f(x):
            return dict(loss=model(x).square().mean())
        loss = objective(f, dict(x=inputs))
        loss.backward()
        optimizer.step()
        with tempfile.TemporaryDirectory() as tmp:
            export(model, Path(tmp))
            with safe_open(str(Path(tmp)/"model.safetensors"), framework="pt") as f:
                self.assertIsNone(f.metadata())
                self.assertEqual(set(f.keys()), {"weight", "bias"})
                torch.testing.assert_close(f.get_tensor("weight"), model.weight)

    def test_sampler(self):
        parts = [RankBatches(range(90), i, 5, 3) for i in range(3)]
        self.assertEqual([j for group in zip(*parts) for batch in group for j in batch], list(range(90)))

    def test_codec(self):
        path = Path("posttrain/adapters/dexjocox/codec.json")
        original = codec(path)
        stats, scales, rules = unpack(pack(original))
        self.assertEqual(len(scales), 7)
        self.assertEqual(len(stats), len(original[0]))
        self.assertEqual(set(rules), set(original[2]))


if __name__ == "__main__":
    unittest.main()
