import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml
from posttrain.config import adapter, load_config
from posttrain.infer import Plan
from posttrain.train import schedule
from posttrain.runtime import deepspeed_settings, resolve_training


class Profiles(unittest.TestCase):
    def test_profiles(self):
        for name in ("bench2dex", "handson", "dexjoco-x"):
            c = load_config("configs/" + name + ".yaml")
            api = adapter(c)
            for key in ("build", "batches", "inputs", "prepare", "load", "plan"):
                self.assertTrue(callable(getattr(api, key)))
            t = c["training"]
            if t["warmup_steps"]:
                self.assertAlmostEqual(schedule(t, t["warmup_steps"]), t["learning_rate"])
            self.assertAlmostEqual(schedule(t, t["max_steps"]), t["min_learning_rate"])

    def test_layouts(self):
        for size in ("2b", "4b", "9b"):
            c = load_config("configs/pretrain-" + size + ".yaml")
            base = Path("pretrain")/size/"config"
            t = yaml.safe_load((base/"training.yaml").read_text())
            world = c["nodes"] * c["gpus_per_node"]
            resolve_training(t, world, stage="pretrain")
            t["deepspeed_config"] = base/t["deepspeed_config"]
            ds = deepspeed_settings(t)
            self.assertEqual(world * t["batch_size"] * t["gradient_accumulation"], ds["train_batch_size"])
            self.assertTrue(t["fla_conv_warmup"]["l2norm"])
            self.assertEqual(t["loss_weights"]["discrete"], 0.01)
            model = yaml.safe_load((base/"model.yaml").read_text())
            rvq = model["joint58_rvq"]
            self.assertEqual(rvq["codec_required_shape"], [8, 16])
            self.assertEqual(rvq["num_causal_rounds"], 64)
            self.assertEqual(rvq["normalization_sha256"], hashlib.sha256(
                Path("pretrain/rvq/normalization/normalization.json").read_bytes()).hexdigest())

    def test_camera(self):
        from posttrain.adapters.handson.handson_ae.optical import fixed_camera
        from posttrain.adapters.handson.handson_ae.encoding import encode, decode
        c = load_config("configs/handson.yaml")
        T = fixed_camera(c["inference"]["camera"])
        self.assertFalse(T.flags.writeable)
        np.testing.assert_allclose(T[:3,:3].T @ T[:3,:3], np.eye(3), atol=1e-7)
        x = np.random.default_rng(1).normal(0, 0.01, (32,52))
        np.testing.assert_allclose(decode(encode(x)), x, atol=1e-6)

    def test_feedback(self):
        p = Plan(np.zeros((32,62)), 16, lambda z, i, state: state[:, :28] + i)
        with self.assertRaises(ValueError):
            p.command(0)
        np.testing.assert_equal(p.command(3, np.ones((2,31))), 4)
        with self.assertRaises(IndexError):
            p.command(16, np.zeros((2,31)))

    def test_qwen(self):
        folder = Path("data/qwen/continuous")
        for name, expected in json.loads((folder/"policy_lock.json").read_text()).items():
            self.assertEqual(hashlib.sha256((folder/name).read_bytes()).hexdigest(), expected)
        cfg = json.loads((folder/"pipeline_config.json").read_text())
        self.assertEqual([cfg[k] for k in ("rgb_width","rgb_height","base_fps","window","context")],
                         [960,540,1,8,0.5])

    def test_wrong_view_order(self):
        cfg = load_config("configs/handson.yaml")
        cfg["data"]["views"].reverse()
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/"bad.yaml"
            f.write_text(yaml.safe_dump(cfg))
            with self.assertRaises(ValueError):
                load_config(f)


if __name__ == "__main__":
    unittest.main()
