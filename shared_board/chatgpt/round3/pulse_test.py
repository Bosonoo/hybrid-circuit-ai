"""R3TL. Save mid-flight, score both routes, then test the cycle."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from pulse_core import Display,Current,Stage,MODELS
from gesture_train import OUT,save


SALTS=(109241,682921)
N=32
SITE=OUT/"R3TL"
KEYS=tuple(tag+item for tag in ("first_","edit_") for item in
           ("point","word","draw","blank_word","blank_draw"))+("cycle",)


def match(left,right):
    return all(torch.equal(a,b) for a,b in zip((*left.values(),*left.out()),
                                                (*right.values(),*right.out()),strict=True))


@torch.inference_mode()
def visit(net,twin,seed):
    net.clear()
    panel=Stage(seed)
    original=Display(seed).hand
    panel.introduce(net)
    panel.request(net)
    step=1+seed%7
    net.wait(step)
    packet=net.record()
    twin.clear()
    twin.restore(packet)
    parity=match(net,twin) and twin.record()==packet
    marks={}
    # Compare every subsequent transition with a separate frozen instance.
    def tick(n):
        nonlocal parity
        for _ in range(n):
            net.wait()
            twin.wait()
            parity &= match(net,twin)

    def check(k,target):
        nonlocal parity
        point=panel.screen.hand.index(original[target])
        expected=tuple(panel.screen.world.motifs[original[target]].tolist())
        word=panel.names[target]
        p,t,d=twin.answer()
        marks[k+"point"]=p==point
        marks[k+"word"]=t==word
        marks[k+"draw"]=d==expected
        for q in (net,twin):
            panel.request(q,blank=True)
        parity &= match(net,twin)
        tick(8)
        _,t,d=twin.answer()
        marks[k+"blank_word"]=t==word
        marks[k+"blank_draw"]=d==expected
    tick(8-step)
    check("first_",panel.direction)
    for fn in (panel.redirect,panel.request):
        for model in (net,twin):
            fn(model)
        parity &= match(net,twin)
    tick(8)
    check("edit_",1-panel.direction)
    for model in (net,twin):
        model.hear(panel.loop,panel.image)
    parity &= match(net,twin)
    tick(8)
    marks["cycle"]=twin.answer()[0]==3
    marks["identical"]=parity and net.record()==twin.record()
    marks["complete"]=all(marks.values())
    h=hashlib.blake2b(digest_size=16)
    for s,a in panel.lectures:
        h.update(s.encode()+a.numpy().tobytes())
    h.update(panel.image.numpy().tobytes())
    h.update(json.dumps((panel.initial,panel.route,panel.direction,panel.source,panel.loop)).encode())
    return marks,h.hexdigest()


def evaluate(tag):
    net=Current(tag)
    twin=Current(tag)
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
