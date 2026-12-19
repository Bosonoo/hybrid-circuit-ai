"""Freeze the independent test hashes, verify disjoint questions and pack once."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from galley_cases import histories,mark,condition
from galley_fresh import visits,fingerprint,layout
from galley_lessons import generate,CODE,STEPS,BATCH,TICKS


def compare():
    questions=[]
    layouts=[]
    for generator,draw in [(histories,condition),(visits,layout)]:
        tests=list(generator())
        assert len(tests)==24
        questions.append({q for _,_,record in tests for q,_ in record})
        layouts.extend(draw(j,t)["scene"] for j in range(24) for t in range(2))
    assert questions[0].isdisjoint(questions[1])
    assert len(set(layouts))==96
    return questions[0]|questions[1]


def create(root,i):
    from tokenizers import Tokenizer
    checks=compare()
    print("tests",mark(),fingerprint(),flush=True)
    folder=root/("v2galleydata"+str(i))
    assert not folder.exists()
    data,receipt,used=generate(root,i)
    assert used.isdisjoint(checks)
    assert data.shape==(STEPS,BATCH,TICKS+1)
    # Disallow a full held instruction, including inside a replay window.
    a=(data&CODE).astype("<u2").tobytes()
    vocab=Tokenizer.from_file(str(root/"v2books"/"edition1"/"alphabet.json"))
    for q in checks:
        row=np.asarray([j+8 for j in vocab.encode(q).ids],dtype="<u2").tobytes()
        assert row not in a
    receipts=dict(receipt,main=mark(),fresh=fingerprint(),overlap=0,tests=len(checks),
                  script=sha256(Path(__file__).read_bytes()).hexdigest(),
                  maker=sha256(Path(__file__).with_name("galley_lessons.py").read_bytes()).hexdigest())
    folder.mkdir()
    (folder/"stream.u16").write_bytes(data.tobytes())
    with (folder/"settings.json").open("x") as fp:
        json.dump(receipts,fp,sort_keys=True)
    print(i,receipt["sha256"],receipt["counts"],receipt["questions"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--seeds",type=int,nargs="+",default=(1,2,3),choices=(1,2,3))
    args=p.parse_args()
    for i in args.seeds:
        create(args.root,i)
