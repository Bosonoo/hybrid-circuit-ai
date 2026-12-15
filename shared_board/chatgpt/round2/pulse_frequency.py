"""PWF. Rebuild the actual sampled lessons from the previous shared stream."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
from pathlib import Path
import re
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from world_units import Codec,Q,Pool,world,BATCH,STREAM_SEED
from world_fit import UPDATES

SET = ("solo","last","earlier","pets")
LINE = re.compile(r"(Okay, your|Your) ("+"|".join(world.tw.NAME_SLOTS)+r")'s name is ([A-Za-z]+)\.")


@lru_cache(maxsize=8192)
def parse(y):
    m = LINE.fullmatch(y)
    if not m:
        return None
    assert m[3] in world.tw.NAMES
    return m[1]=="Your",m[2],m[3]


class History:
    def __init__(self):
        self.items = {}
        self.last = ""

    def classify(self,i,entry):
        if entry:
            question,who,what = entry
            if not question:
                self.items[who] = (what,i)
                self.last = who
                return
            assert self.items[who][0]==what and self.last
            group = "solo" if len(self.items)==1 else ("last" if who==self.last else "earlier")
            recent = self.items[self.last][0]
            ispet = {who,self.last}=={"dog","cat"}
            return group,who,recent,ispet,i-self.items[who][1]


def rebuild(seed):
    c = Codec()
    spec = load_json(HERE/"results"/"DW1"/f"DW1_input_{seed}_result.json")
    pool = Pool(c,seed)
    assert pool.hash==spec["pool"] and pool.live==spec["practice_count"]
    assert c.hash==spec["vocabulary"] and len(pool.buf)==spec["pairs"] and UPDATES==spec["updates"]
    h = hashlib.blake2b(digest_size=16)
    freq = np.zeros(len(pool.buf),dtype=np.int64)
    for i in range(UPDATES):
        which = np.random.default_rng([STREAM_SEED,seed,i]).integers(len(pool.buf),size=BATCH)
        assert np.array_equal(pool.step(i,h,"cpu").numpy(),pool.buf[which])
        np.add.at(freq,which,1)
    assert h.hexdigest()==spec["practice"] and freq.sum()==BATCH*UPDATES

    @lru_cache(maxsize=65536)
    def event(row):
        raw,end = c.decode(row)
        assert end
        return parse(raw)

    counts = Counter()
    for idx,n in enumerate(freq.tolist()):
        if n==0:
            continue
        story = History()
        cuts = 0
        for j,row in enumerate(pool.buf[idx]):
            if row[0]==0:
                break
            if row[0]==1:
                cuts += 1
                story = History()
                continue
            counts["turns"] += n
            point = story.classify(j,event(row[Q:].tobytes()))
            if point:
                group,who,recent,pets,gap = point
                assert gap>0
                counts[group] += n
                if pets:
                    assert group=="earlier"
                    counts["pets"] += n
        assert cuts==1
    return dict(seed=seed,practice=h.hexdigest(),pool=pool.hash,updates=UPDATES,
                practice_count=pool.live,draws=int(freq.sum()),distinct_pairs=int(np.count_nonzero(freq)),
                histogram_hash=hashlib.blake2b(freq.astype("<i8").tobytes(),digest_size=16).hexdigest(),
                counts={j:counts[j] for j in (*SET,"turns")})


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seeds",type=int,nargs="+",choices=(1,2,3))
    p.add_argument("--check",action="store_true")
    opt = p.parse_args()
    torch.set_num_threads(1)
    for seed in opt.seeds:
        data = rebuild(seed)
        fn = f"PWF_input_{seed}_result.json"
        if opt.check:
            assert data==load_json(HERE/"results"/"PWF"/fn)
        else:
            save_json(WORK/fn,data)
        print("Practice reconstruction",seed,"matched all 18000 batches",flush=True)
