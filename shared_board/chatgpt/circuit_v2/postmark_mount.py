"""Integrate trained static coefficients into one policy. No emulator access."""
from pathlib import Path
from hashlib import sha256
import json

import numpy as np
from postmark_cell import Hand


def load(dir,name,receipt="fit",key="weights"):
    proof=json.loads((dir/(receipt+".json")).read_bytes())
    source=dir/(name+".npz")
    assert sha256(source.read_bytes()).hexdigest()==proof[key]
    with np.load(source,allow_pickle=False) as z:
        arrays={k:v.copy() for k,v in z.items()}
    return arrays,proof


def mount(root,kind,seed,timer=False,edition="postmark"):
    eye,proof=load(root/("v2"+edition+"eye"+str(seed)),"optics")
    motor,fit=load(root/("v2porthole"+kind+str(seed)),"go")
    assert fit["seed"]==proof["seed"]==seed and fit["kind"]==kind
    assert not (set(eye)&set(motor))
    stats=json.loads((root/"v2portholeschool"/"receipt.json").read_bytes())
    source=root/"v2portholeschool"/"eyes.npz"
    assert sha256(source.read_bytes()).hexdigest()==fit["training"]==stats["array"]
    with np.load(source,allow_pickle=False) as z:
        # Coefficients from the practice glyph projection by order of labels.
        # Average all practice views and discard the training set. No test image.
        contact=z["cue"].reshape(32,26,144).mean(0)
    p=dict(**motor,**eye,contact=contact)
    stamp=sha256()
    for k,x in sorted(p.items()):
        stamp.update(k.encode("ascii"))
        stamp.update(x.tobytes())
    return Hand(p,kind,timer),dict(optics=proof["weights"],body=fit["weights"],weights=stamp.hexdigest(),
                                    count=sum(w.size for w in p.values()),fitted=fit["count"]+proof["count"])
