"""Freeze JOTR cases separately, check leakage and save the practice data."""
from hashlib import sha256
from pathlib import Path
import argparse
import sys
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from jot_cases import stamp,visits
from jotr_lessons import NOTES,THING,COLOUR,generate,digest,CODE
from galley_pack import compare


def exclusions():
    seen=set()
    cases=visits()
    for r in cases:
        for target in (r["old"],r["new"]):
            c,n=target.split()
            assert c in COLOUR and target not in NOTES
            assert (n not in THING)==bool(r["unseen"])
        seen.update(r[k] for k in ("start","leave","replace","look","sum"))
    return seen|compare()


def pack(root,seed):
    from tokenizers import Tokenizer
    forbidden=exclusions()
    data,meta,words=generate(root,seed)
    assert not forbidden&words
    vocab=Tokenizer.from_file(str(root/"v2books/edition1/alphabet.json"))
    body=(data&CODE).astype("<u2").tobytes()
    overlap=sum(np.asarray([i+8 for i in vocab.encode(q).ids],dtype="<u2").tobytes() in body for q in forbidden)
    assert not overlap,overlap
    history=dict(meta,trial=stamp(),overlap=overlap,
              forbidden=sha256(json.dumps(sorted(forbidden)).encode()).hexdigest(),
              held=len(forbidden),maker=digest(Path(__file__).with_name("jotr_lessons.py")),
              check=digest(Path(__file__)))
    folder=root/("v2jotrdata"+str(seed))
    folder.mkdir(exist_ok=True)
    x=folder/"settings.json"
    stream=folder/"stream.u16"
    if x.exists():
        assert json.loads(x.read_bytes())==history and digest(stream)==meta["sha256"]
    else:
        with stream.open("xb") as f:
            f.write(data.tobytes())
        with x.open("x") as f:
            json.dump(history,f,sort_keys=True)
    print(seed,stamp(),meta["sha256"],len(forbidden),overlap,meta["counts"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    a=cli.parse_args()
    for seed in (1,2,3):
        pack(a.root,seed)
