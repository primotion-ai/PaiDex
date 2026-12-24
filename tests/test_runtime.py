import os
from unittest import TestCase
from unittest.mock import patch
import math
import numpy as np

from posttrain.config import load_config
from posttrain.runtime import resolve_training
from posttrain.adapters.bench2dex.four_sampler import opening_slots
from posttrain.adapters.dexjocox.batches import Batches


class RuntimeTests(TestCase):
    @patch.dict(os.environ, {}, clear=True)
    def test_budget(self):
        for name in ("pretrain-2b", "pretrain-4b", "pretrain-9b", "rvq", "bench2dex", "handson", "dexjoco-x"):
            path = f"configs/{name}.yaml"
            load_config(path)
            if name == "rvq" or name.startswith("pretrain-"):
                with self.assertRaisesRegex(ValueError, "PAIDEX_MAX_STEPS"):
                    load_config(path, require_steps=True)
            with patch.dict(os.environ, PAIDEX_NODES="3", PAIDEX_GPUS_PER_NODE="2",
                            PAIDEX_BATCH_SIZE="5", PAIDEX_MAX_STEPS="37"):
                cfg = load_config(path, require_steps=True)
                tc = cfg.get("training", cfg)
                self.assertEqual(tc["expected_global_batch_size"], 30)
                self.assertEqual(tc["max_steps"], 37)
                if "fla_conv_warmup" in tc:
                    self.assertEqual(tc["fla_conv_warmup"]["world_size"], 6)

    @patch.dict(os.environ, {}, clear=True)
    def test_invalid_budget(self):
        with patch.dict(os.environ, PAIDEX_BATCH_SIZE="0"):
            with self.assertRaises(ValueError):
                resolve_training({}, 1)
        with patch.dict(os.environ, PAIDEX_MAX_STEPS="7", PAIDEX_WARMUP_STEPS="7"):
            with self.assertRaises(ValueError):
                resolve_training({}, 1)

    @patch.dict(os.environ, {}, clear=True)
    def test_launch_requires_explicit_steps(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from posttrain.launch import main
        for args in ([], ["--max-steps", "0"], ["--max-steps", "-1"], ["--max-steps", "1.5"]):
            argv = ["launch", "--config", "configs/pretrain-2b.yaml", *args]
            with patch("sys.argv", argv), patch("subprocess.run") as prepare, patch("os.execve") as launch:
                with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit) as exc:
                    main()
                self.assertEqual(exc.exception.code, 2)
                self.assertIn("--max-steps", err.getvalue())
                prepare.assert_not_called()
                launch.assert_not_called()
        with self.assertRaisesRegex(ValueError, "PAIDEX_MAX_STEPS"):
            resolve_training({"max_steps": 7}, 1, require_steps=True, stage="pretrain")

    @patch.dict(os.environ, {}, clear=True)
    def test_posttrain_defaults(self):
        from pathlib import Path
        import yaml
        from posttrain.launch import main
        for name in ("bench2dex", "handson", "dexjoco-x"):
            path = Path(f"configs/{name}.yaml")
            steps = yaml.safe_load(path.read_text())["training"]["max_steps"]
            cfg = load_config(path, require_steps=True)
            self.assertEqual(cfg["training"]["max_steps"], steps)
            self.assertEqual(cfg["training"]["warmup_steps"], steps // 20)
            with patch("sys.argv", ["launch", "--config", str(path)]), patch("os.execve") as launch:
                main()
                self.assertIn("posttrain.train", launch.call_args.args[1])

    @patch.dict(os.environ, {}, clear=True)
    def test_steps_reach_training_workers(self):
        from pathlib import Path
        from posttrain.launch import main
        for cfg in sorted(Path("configs").glob("*.yaml")):
            argv = ["launch", "--config", str(cfg), "--max-steps", "37"]
            with patch.dict(os.environ, PAIDEX_MAX_STEPS="9"), patch("sys.argv", argv), \
                    patch("subprocess.run"), patch("os.execve") as launch:
                main()
                _, cmd, env = launch.call_args.args
                self.assertEqual(env["PAIDEX_MAX_STEPS"], "37")
                if cfg.stem == "rvq":
                    self.assertEqual(cmd[cmd.index("--steps") + 1], "37")

    def test_batch_layouts(self):
        for world, batch in ((1, 1), (3, 5), (2, 37)):
            total = world * batch
            count = sum(len(opening_slots(r, i, world, batch))
                        for i in range(32) for r in range(world))
            self.assertEqual(count, total)
            ds = Batches.__new__(Batches)
            ds.batch, ds.world = batch, world
            ds.groups = [(None, [99])] * 42
            ds.deck = lambda group, epoch: np.arange(99)
            period = math.lcm(total, len(ds.groups))
            groups = [ds.pick(i)[0] for i in range(period)]
            self.assertEqual(set(np.bincount(groups)), {period // len(ds.groups)})
