"""Build offsets without copying video. Validation arrays are supplied separately."""
from pathlib import Path
import shutil, json
import numpy as np
from codebook.common import config, save_json, sha
from codebook.bundles import row_indices, domain_of, bundle_of

def main():
    c=config()
    out=Path(c['codec_output'])
    out.mkdir(exist_ok=True,parents=True)
    if (out/'PREP_STATUS.json').exists():
        raise FileExistsError(out)
    root=Path(c['dataset_root'])
    totals=dict.fromkeys(c['sources'],0)
    with open(c['train_manifest'],'rb') as f, (out/'train.offsets').open('wb') as index:
        while True:
            offset=f.tell()
            line=f.readline()
            if not line: break
            row=json.loads(line)
            totals[domain_of(bundle_of(row))]+=len(row_indices(row))
            index.write(offset.to_bytes(8,'little'))
    if not all(totals.values()): raise ValueError(totals)
    for filename in ('heldout_packages.json','validation.npz'):
        shutil.copyfile(root/filename,out/filename)
    from codebook.normalization import load_stats
    np.savez(out/'normalization.npz',**load_stats(c['normalization']))
    for ext in ('.json',):
        src=Path(c['normalization']).with_suffix(ext)
        shutil.copyfile(src,out/src.name)
    save_json(out/'PREP_STATUS.json',dict(phase='complete',windows=totals,
              input_sha256=c['input_sha256'],manifest_sha256=sha(c['train_manifest'])))

if __name__=='__main__': main()
