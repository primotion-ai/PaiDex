from pathlib import Path
import sys, yaml
from paidex_pretrain.data.sampled_manifest import prepare_manifest

cfg = Path(sys.argv[1])
data = cfg / "data.yaml"
print(prepare_manifest(Path(yaml.safe_load(data.read_text())["data_root"]).resolve(),
                       Path(sys.argv[2]).resolve(), cfg / "normalization.json", data))
