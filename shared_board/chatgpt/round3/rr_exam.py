"""R3RETEACHR. Same paired returns and graph checks on fresh worlds."""
import argparse
from pathlib import Path
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from rr_cell import Relearn,ARMS,CODE,SALTS
from rt_world import STYLES,NOISE,scene
from lex_cell import store,checksum,TAGS,OUT,numeric,fingerprint
from rt_exam import stream

@torch.inference_mode()
def examine(tag):
    start=int(time.time())
    models={a:Relearn(tag,a) for a in ARMS}
    proof=lambda:{a:checksum(m) for a,m in models.items()}
    orig=proof()
    assert len(set(orig.values()))==1
    panels=[]
    for s in SALTS:
        for kind in STYLES:
            d=scene(s,kind)
            # All four arms are identical before the first lesson.
            base=models["prior"].observe(d.w.intro)
            initial=fingerprint(numeric(base))
            count=0 if kind=="short" else NOISE
            arms={a:stream(m,d,base,count) for a,m in models.items()}
            assert fingerprint(numeric(base))==initial
            panels.append(dict(salt=s,style=kind,proof=d.proof(),prefix=initial,arms=arms))
            print(tag,s,kind,int(time.time())-start,flush=True)
    assert proof()==orig
    store(OUT/CODE/(tag+"_test.json"),dict(tag=tag,started=start,ended=int(time.time()),
            models=orig,panels=panels))


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    for t in p.parse_args().jobs:
        examine(t)
