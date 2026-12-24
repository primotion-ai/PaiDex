import numpy as np, json
from pathlib import Path

def unpack(x):
    if isinstance(x,list): return list(map(unpack,x))
    if not isinstance(x,dict): return x
    if 'items' in x: return {unpack(k):unpack(v) for k,v in x['items']}
    if 'tuple' in x: return tuple(map(unpack,x['tuple']))
    return np.asarray(x['array'],dtype=x['dtype'])

def codec(path):
    return unpack(json.loads(Path(path).read_text()))


def pack(x):
    if isinstance(x, dict):
        return {"items": [[pack(k), pack(v)] for k, v in x.items()]}
    if isinstance(x, tuple):
        return {"tuple": list(map(pack, x))}
    if isinstance(x, list):
        return list(map(pack, x))
    if isinstance(x, np.ndarray):
        return {"array": x.tolist(), "dtype": str(x.dtype)}
    if isinstance(x, np.generic):
        return x.item()
    return x
