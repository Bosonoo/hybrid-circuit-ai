"""Rebuild DW1 inputs independently and check that no reserved drawings appeared."""
from pathlib import Path
import sys
import argparse
import hashlib
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from world_units import Pool,Codec,world,Q,STOP,STREAM_SEED,BATCH,source_id
from world_fit import setup,UPDATES,digest
from lessons import HERE,WORK,load_json,save_json


def rebuild(s,c,steps=UPDATES):
    pool = Pool(c,s)
    grip = pool.buf
    assert ((grip[:,:,0]==STOP).sum(1)==1).all()
    assert (grip[:,:,0]!=0).sum()==pool.live+len(grip)
    assert not (grip==2).any()
    # Inspect one copy of every distinct practice utterance and reply.
    # All rows are unsigned bytes, so there is a single canonical form.
    single = set()
    for a in grip:
        single.update(r.tobytes() for r in a if r[0]>1)
    reserved = {world.strokes(p) for p in world.HELD}
    for row in single:
        q = "".join(c.lex[i] for i in row[:Q] if i)
        a,end = c.decode(row[Q:])
        assert end and not world.novel(q) and not world.novel(a) and a not in reserved
        assert c.question(q)==list(row[:Q])
        assert all(i!=2 for i in row)
    h = hashlib.blake2b(digest_size=16)
    for step in range(steps):
        gen = np.random.default_rng([STREAM_SEED,s,step])
        ix = gen.integers(len(grip),size=BATCH)
        x = grip[ix]
        h.update(x.tobytes())
    import torch
    last = digest(dict(last=torch.from_numpy(x[:,:,:Q]).long()))[:32]
    return dict(last=last,pool=source_id(grip.tobytes()),practice=h.hexdigest(),vocabulary=c.hash,
                practice_count=pool.live,pairs=len(grip),updates=steps,distinct=len(single))


def check(tag="DW1",replay=False):
    folder = HERE/"results"/tag
    for seed in range(1,4):
        file = f"{tag}_input_{seed}_result.json"
        if replay:
            row = rebuild(seed,Codec())
            save_json(WORK/file,row)
        else:
            row = load_json(WORK/file)
            for arm in "CG":
                m = load_json(folder/f"{tag}_{arm}{seed}_result.json")["model"]
                assert all(m[k]==v for k,v in row.items() if k!="distinct")
            save_json(folder/file,row)
        print(seed,row["practice"],row["distinct"],"different practice lines",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replay",action="store_true")
    a = p.parse_args()
    setup()
    check(replay=a.replay)
