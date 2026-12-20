"""Audit just the 16 added finite streams. Never infer unseen global training."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import re
import sys
import time

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0,str(Path(__file__).resolve().parent))
from abacus_cases import cases,mark,simple


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def exposure(root,seed):
    source=root/("v2refraindata"+str(seed))
    path=source/"stream.u16"
    meta=json.loads((source/"settings.json").read_bytes())
    alphabet=root/"v2books"/"edition1"/"alphabet.json"
    assert digest(path)==meta["sha256"] and digest(alphabet)==meta["alphabet"]
    codec=Tokenizer.from_file(str(alphabet))
    codes=np.fromfile(path,dtype="<u2").reshape(16,5120*256+1)&4095
    prompts=Counter()
    numeric=Counter()
    tasks={r["prompt"] for r in cases()}
    exact=0
    incomplete=0
    scanned=0
    for seq in codes:
        for start in np.flatnonzero(seq==1):
            prompt=seq[start+1:start+257]
            edge=np.flatnonzero(prompt==3)
            if not len(edge):
                incomplete+=1
                continue
            n=int(edge[0])
            assert np.all(prompt[:n]>=8)
            text=codec.decode((prompt[:n]-8).tolist())
            prompts[text]+=1
            scanned+=1
            exact+=int(text in tasks)
            values=re.findall(r"(?<!\w)[0-9]{1,3}(?!\w)",text)
            if len(values)!=2:
                continue
            a,b=map(int,values)
            answer=seq[start+n+3:start+n+20]
            stop=np.flatnonzero(answer==3)
            if not len(stop):
                continue
            piece=answer[:stop[0]]
            if len(piece) and np.all(piece>=8) and simple(codec.decode((piece-8).tolist()))==str(a+b):
                numeric[a,b]+=1
    # Rule out any full test query exceeding the length scanned above.
    encoded=[np.array([1,*[v+8 for v in codec.encode(q).ids],3],dtype="<u2").tobytes() for q in tasks]
    # Full queries have at most 255 pieces, so the bound above is sufficient.
    assert max(map(len,encoded))<256*2
    assert all(codec.decode(codec.encode(q).ids)==q for q in tasks)
    table=[dict(block=q["block"],task=q["task"],exact=prompts[q["prompt"]],
                sums=numeric[q["left"],q["right"]],swaps=numeric[q["right"],q["left"]])
           for q in cases()]
    return dict(seed=seed,source=meta["sha256"],alphabet=meta["alphabet"],deck=mark(),
                scanned=scanned,skipped=incomplete,identical=exact,different=len(tasks),
                source_pairs=len(numeric),source_sums=sum(numeric.values()),counts=table,
                program=digest(Path(__file__)))


if __name__=="__main__":
    root=Path(sys.argv[1])
    for seed in (1,2,3):
        f=root/("v2abacuscourse"+str(seed))
        f.mkdir(exist_ok=True)
        out=f/"count.json"
        if out.exists():
            continue
        start=time.monotonic()
        audit=exposure(root,seed)
        with out.open("x") as target:
            json.dump(audit,target,sort_keys=True)
        print(seed,audit["deck"],audit["different"],audit["scanned"],audit["skipped"],audit["identical"],
              audit["source_pairs"],sum(r["sums"]>0 and r["task"]=="regular" for r in audit["counts"]),
              round(time.monotonic()-start,1),flush=True)
