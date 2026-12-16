"""R3ZR. Unchanged controls, original spelling current, common carrier."""
import argparse
import json
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from spelling_test import (verify,retained,GAPS,proof,OUT,save,base,factory,checksum,
                           Player,weights,converse,test)
import spelling_cases as old
from spelling_carrier import factory as carrier

CODE="R3ZR"
SALTS=(247343,762941,969503)
OTHER=(835121,940049,126833)
ASK=(
    "Would you remind me what I call my {}?", "I forgot my {}'s name. What is it?",
    "Name of my {}, please.", "Now, how do I call my {}?",
    "What did I say my {} is named?", "What was that name for my {}?",
    "What's the name of my {} again?", "Have you got my {}'s name?",
)
MORE=(
    "One more time, what was the name?", "Mind saying their name again?",
    "Remind me of their name, please.", "What name was that?",
    "Say it once again please.", "And their name again?",
    "What had I called them?", "Name again, please.",
)
assert not set(ASK)&set(old.TRAIN+old.SHORT+old.NEW+old.OLD+old.ASK+old.ASK2+old.ASK_FRESH+old.prior.ASK2)
assert not set(MORE)&set(old.FOCUS+old.FOLLOW+old.MORE_ASK+old.AGAIN+old.prior.MORE_ASK)


def twins(salt,condition):
    familiar=old.stories(salt,condition)
    if salt==969503:
        return familiar
    for i,row in enumerate(familiar):
        a=row[0][0].split()[1].split("'")[0]
        row[3]=(ASK[i%8].format(a),*row[3][1:])
        row[4]=(MORE[(i//8)%8],*row[4][1:])
    return familiar


@torch.inference_mode()
def run(seed,dev):
    verify(seed)
    shared=weights(seed)
    controls=retained(OTHER)
    paired={f"{s}_{k}":twins(s,k) for s in SALTS for k in GAPS}
    stamps={k:proof(v) for k,v in {**controls,**paired}.items()}
    path=OUT/CODE/f"test_{seed}.json"
    doc=dict(seed=seed,proof=stamps)
    if path.exists():
        doc=json.loads(path.read_text(encoding="utf8"))
        assert doc["seed"]==seed and doc["proof"]==stamps
    for f in "CG":
        tag=f+str(seed)
        for suffix,build in (("Y",base),("Z",factory),("R",carrier)):
            raw=suffix=="Y"
            key=f+suffix
            model=build(tag,dev,source=shared)
            identity=dict(ear=checksum(model.ear),selector=checksum(model.router),
                          bridge="" if raw else checksum(model.bridge))
            result=doc.setdefault(key,dict(identity=identity,retained={},pairs={}))
            assert identity==result["identity"]
            player=Player(model,64)
            for label,group in controls.items():
                if label in result["retained"]:
                    continue
                data,_=converse(player,group,boundaries=[6] if label=="two" else [],details=True)
                result["retained"][label]=data
                save(path,doc)
                print(seed,key,label,flush=True)
            del player
            player=Player(model,128)
            for name,group in paired.items():
                if name in result["pairs"]:
                    continue
                result["pairs"][name]=test(player,group,raw)
                save(path,doc)
                print(seed,key,name,flush=True)
            del player


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--seed",nargs="+",type=int,required=True)
    args=cli.parse_args()
    torch.set_num_threads(1)
    for seed in args.seed:
        run(seed,args.device)
