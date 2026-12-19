"""Independent pre-fit leakage check and frozen numerical packing."""
from hashlib import sha256
import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from waymark_lessons import generate,OBJECTS,TICKS,BATCH,STEPS,CODE,digest
from waymark_cases import visits,fingerprint
from carry_cases import cases,QUESTION,label
from galley_pack import compare
from ribbon_cases import SECTIONS,questions,stamp


def exclusions():
    objects={r[-1] for r in cases()}
    assert len(objects)==24 and objects.isdisjoint(OBJECTS)
    assert {r[-1][1][1] for r in visits()}.isdisjoint(OBJECTS)
    old=compare()
    carry={s for i,j,s,a in cases()}|{QUESTION}
    new={s for i,pairs in visits() for s,a in pairs}
    long={s for i in (0,1) for kind in SECTIONS for s in questions(i,kind)}
    assert not (old&new or carry&new or long&new)
    return old|new|carry|long


def create(root,i):
    from tokenizers import Tokenizer
    held=exclusions()
    folder=root/("v2waymarkdata"+str(i))
    data,meta,seen=generate(root,i)
    assert held.isdisjoint(seen) and data.shape==(STEPS,BATCH,TICKS+1)
    encoded=(data&CODE).astype("<u2").tobytes()
    vocab=Tokenizer.from_file(str(root/"v2books/edition1/alphabet.json"))
    overlaps=0
    for q in sorted(held):
        ids=np.asarray([v+8 for v in vocab.encode(q).ids],dtype="<u2").tobytes()
        overlaps+=int(ids in encoded)
    assert overlaps==0,overlaps
    body=dict(**meta,tests=len(held),overlap=overlaps,carry=label(),new=fingerprint(),story=stamp(),
              maker=digest(Path(__file__).with_name("waymark_lessons.py")),script=digest(Path(__file__)),
              holdout=sha256(json.dumps(sorted(held)).encode()).hexdigest())
    folder.mkdir(exist_ok=True)
    if (folder/"settings.json").exists():
        assert json.loads((folder/"settings.json").read_bytes())==body
        assert digest(folder/"stream.u16")==meta["sha256"]
    else:
        with (folder/"stream.u16").open("xb") as f:
            f.write(data.tobytes())
        with (folder/"settings.json").open("x") as f:
            json.dump(body,f,sort_keys=True)
    print(i,len(held),overlaps,meta["sha256"],meta["counts"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("--seeds",nargs="+",type=int,choices=(1,2,3),default=(1,2,3))
    a=cli.parse_args()
    for i in a.seeds:
        create(a.root,i)
