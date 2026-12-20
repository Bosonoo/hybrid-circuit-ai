"""An alignment-only wrapper around the pinned BOOKPLATE trainer.

A single detached space piece can precede a word. It is not a word start.
The two affected practice labels move ahead by one site. No change to the
model inputs, scoring, data ordering, original code or evaluation method.
"""
import argparse
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookplate_train as bp


ORIGINAL=bp.answer
ADJUSTED={1:(),2:(1161,),3:(356,)}
TRAIN="7bd8747e1bdaaf8008139cc6270f1804c7c840740089aef5a0d3dbda4f67790c"


def align(port,example,ids):
    pos,words=ORIGINAL(port,example,ids)
    if pos!=bp.N and [words[0]]==port.encode(bp.codes(" ")):
        assert ids[pos]==words[0] and words[1]!=3 and words[-1]==0
        return pos+1,words[1:]+[0]
    return pos,words


def check(seed,eye,port):
    rows=bp.practice(seed)[1]
    changed=[]
    targets=[]
    for offset in range(0,len(rows),32):
        subset=rows[offset:offset+32]
        blocks=[[7,*port.encode(bp.codes(e["body"])),7] for e in subset]
        x=torch.nn.utils.rnn.pad_sequence([torch.tensor(a) for a in blocks],batch_first=True,padding_value=4)
        lights=torch.cat((torch.zeros(*x.shape,bp.LIGHT-eye.shape.shape[-1]),eye.shape[x]),-1)
        start,_,obj=bp.patches(bp.fields(eye,x,lights),eye.code[3])
        for j,(r,s) in enumerate(zip(subset,blocks,strict=True)):
            label=align(port,r,s)
            if label!=ORIGINAL(port,r,s):
                changed.append(offset+j)
            pos,o=label
            if r["body"]:
                assert start[j,pos] and torch.equal(obj[j,pos],eye.code[o].flatten())
            else:
                assert pos==bp.N and r["value"]=="unknown"
            targets.append(label)
    assert tuple(changed)==ADJUSTED[seed] and len(targets)==bp.COUNT
    return dict(seed=seed,positions=changed,labels=bp.signature(targets),n=len(rows),
                trainer=TRAIN,fix=bp.digest(Path(__file__)),course=bp.signature(bp.practice(seed)))


def run(root,family,seed,test=False):
    assert bp.source()["bookplate_train"]==TRAIN
    torch.set_num_threads(1)
    actor,_,_=bp.assembly(root,family,seed,"live")
    for k in ((1,2,3) if test else (seed,)):
        proof=check(k,actor.net.reader,actor.port)
        print("verified",k,proof["n"],proof["positions"],proof["labels"],flush=True)
    del actor
    if test:
        return
    folder=root/("v2bookplatefit"+family+str(seed))
    folder.mkdir(exist_ok=True)
    receipt=folder/"alignment.json"
    if receipt.is_file():
        assert json.loads(receipt.read_bytes())==proof
    else:
        assert not any((folder/(k+".json")).exists() for k in bp.KINDS) or not proof["positions"]
        bp.store(receipt,proof)
    assert bp.answer is ORIGINAL
    try:
        bp.answer=align
        bp.train(root,family,seed)
    finally:
        bp.answer=ORIGINAL


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=bp.FAMILIES)
    cli.add_argument("seed",choices=(1,2,3),type=int)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    run(args.root,args.family,args.seed,args.check)
