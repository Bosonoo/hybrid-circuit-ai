"""R3XL. Restart from the middle of one split pulse."""
import argparse
import csv
import json
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from branch_core import Branch,Room,Display,MODELS
from pulse_test import match
from gesture_train import OUT,save

SITE=OUT/"R3XL"
SALTS=(491083,821773)
N=32
KEYS=tuple(prefix+k for prefix in ("middle_","bottom_") for k in
           ("point","word","draw","blank_word","blank_draw"))+("split","decline","replacement")


@torch.inference_mode()
def visit(brain,copy,seed):
    room=Room(seed)
    labels=Display(seed).hand
    brain.clear()
    room.lesson(brain)
    brain.hear(room.first,room.image)
    step=1+seed%3
    brain.wait(step)
    state=brain.record()
    copy.clear()
    copy.restore(state)
    same=match(brain,copy) and state==copy.record()
    def tick(n):
        nonlocal same
        for _ in range(n):
            brain.wait()
            copy.wait()
            same &= match(brain,copy)
    def hear(sentence,image):
        nonlocal same
        brain.hear(sentence,image)
        copy.hear(sentence,image)
        same &= match(brain,copy)
    tick(32-step)
    hear(room.filler,room.image)
    v,_=brain.view(room.names)
    marks=dict(split=bool(v[0]<.15 and v[1]>=.15 and v[2]>=.15))
    forks=[net.record() for net in (brain,copy)]
    def trial(text,dark=False):
        nonlocal same
        for net,buf in zip((brain,copy),forks,strict=True):
            net.restore(buf)
        same &= match(brain,copy)
        hear(text,room.dark if dark else room.image)
        tick(8)
        same &= brain.record()==copy.record()
        return copy.answer()
    def point(target):
        return room.screen.hand.index(labels[target])
    for j,prefix in enumerate(("middle_","bottom_"),1):
        target=3-j
        picture=tuple(room.screen.world.motifs[labels[target]].tolist())
        term=room.names[target]
        p,w,d=trial(room.choice[j])
        marks[prefix+"point"]=p==point(target)
        marks[prefix+"word"]=w==term
        marks[prefix+"draw"]=d==picture
        _,w,d=trial(room.choice[j],True)
        marks[prefix+"blank_word"]=w==term
        marks[prefix+"blank_draw"]=d==picture
    marks["decline"]=trial(room.choice[0])[0]==3
    marks["replacement"]=trial(room.redirect)[0]==point(0)
    marks["identical"]=same
    marks["complete"]=all(marks.values())
    return marks,room.stamp()


def evaluate(tag):
    net=Branch(tag)
    twin=Branch(tag)
    assert net.size()==93368
    result=dict(tag=tag,model=net.identity,bytes=net.size(),panels=[])
    for salt in SALTS:
        records=[visit(net,twin,salt+i) for i in range(N)]
        bits={k:"".join(str(int(m[k])) for m,_ in records) for k in (*KEYS,"identical","complete")}
        result["panels"].append(dict(salt=salt,tests=[z for _,z in records],bits=bits))
        print(tag,salt,bits["complete"].count("1"),flush=True)
    save(SITE/(tag+".json"),result)


def report():
    rows=[]
    inputs={}
    for tag in MODELS:
        d=json.loads((SITE/(tag+".json")).read_text())
        assert d["tag"]==tag and d["bytes"]==93368 and len(d["panels"])==2
        for salt,p in zip(SALTS,d["panels"],strict=True):
            assert p["salt"]==salt and len(set(p["tests"]))==N
            assert inputs.setdefault(salt,p["tests"])==p["tests"]
            bits=p["bits"]
            assert set(bits)==set(KEYS)|{"complete","identical"}
            assert all(len(v)==N and set(v)<={"0","1"} for v in bits.values())
            assert bits["complete"]=="".join(str(int(all(bits[k][i]=="1" for k in (*KEYS,"identical"))))
                                              for i in range(N))
            scores={k:bits[k].count("1") for k in (*KEYS,"identical","complete")}
            good=(scores["complete"]>=.80*N and scores["identical"]==N and
                  all(scores[k]>=.90*N for k in KEYS))
            rows.append(dict(tag=tag,seed=tag[-1],family=tag[0],salt=salt,n=N,**scores,passed=int(good)))
    assert not set(inputs[SALTS[0]])&set(inputs[SALTS[1]])
    with (SITE/"per_panel.csv").open("w",newline="",encoding="utf8") as file:
        output=csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator="\n")
        output.writeheader()
        output.writerows(rows)
    print("passed",sum(z["passed"] for z in rows),"/",len(rows))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--report",action="store_true")
    opt=cli.parse_args()
    torch.set_num_threads(1)
    if not opt.report:
        for key in MODELS:
            evaluate(key)
    report()
