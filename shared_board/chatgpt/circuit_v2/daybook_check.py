"""Private audit of all complete and truncated owner turns in SPINDLE."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import sys
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from daybook_cases import subjects,lock,query,steps
from spindle_pack import unpack
from spindle_cases import lock as course
from book_train import digest,store
from tokenizers import Tokenizer
from spindle_train import ALPHABET


def norm(text):
    return " ".join(text.casefold().split())


def run(root):
    path=root/"v2daybookcheck"
    path.mkdir(exist_ok=True)
    book=root/"v2books/edition1/alphabet.json"
    assert digest(book)==ALPHABET
    tok=Tokenizer.from_file(str(book))
    prompts={norm(query(x,k,t)) for x in subjects() for k in ("short","long")
             if k=="short" or x["index"]==0 for t in steps(k)}
    for seed in (1,2,3):
        source=root/("v2spindledata"+str(seed))
        info=json.loads((source/"settings.json").read_bytes())
        stream=source/"stream.u16"
        assert digest(stream)==info["sha256"] and info["test"]==course()
        stamp=dict(program=digest(Path(__file__)),cases=lock(),source=info["sha256"],
                   seed=seed,alphabet=ALPHABET,distinct=len(prompts))
        out=path/("queries"+str(seed)+".json")
        if out.exists():
            t=json.loads(out.read_bytes())
            assert stamp==t["stamp"] and t["hits"]==0
            continue
        seen=Counter()
        total=0
        t0=time.monotonic()
        for row in np.fromfile(stream,dtype="<u2").reshape(16,-1):
            for side,text in unpack(row&4095,tok):
                if side!=1:
                    continue
                total+=1
                key=norm(text)
                if key in prompts:
                    seen[sha256(key.encode()).hexdigest()]+=1
        store(out,dict(stamp=stamp,hits=sum(seen.values()),collisions=seen,
                       total=total,seconds=time.monotonic()-t0))
        print("DAYBOOK",seed,total,len(prompts),sum(seen.values()),round(time.monotonic()-t0,1),flush=True)
        assert not seen


if __name__=="__main__":
    run(Path(sys.argv[1]))
