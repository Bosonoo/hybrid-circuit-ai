"""Isolated visual key activation. Privileged fields are used only for scoring."""
from pathlib import Path
from hashlib import sha256
import json
import time
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from visitkeys import reference
from porthole_light import CENTRES
from porthole_cell import Controller
from porthole_practice import board,ALPHA,TEST,REPEAT,PRACTICE

LIMIT=150


def examples():
    for i,n in enumerate(TEST):
        for j,name in enumerate(ALPHA):
            yield "held",n,j,name,i%2,(i+j//2)%2*16
    for test in ("standard","covered"):
        for j,name in enumerate(ALPHA):
            yield test,REPEAT,j,name,0,(j//2)%2*16


def execute(model,d,hide):
    frame=d.frame()
    volt=model.initial()
    path=[]
    marks=[]
    held=False
    cut=0
    tick=0
    first=None
    # Physical pressure history, no chosen key or hidden button state.
    for step in range(1,LIMIT+1):
        rgb=np.asarray(frame)
        if hide:
            rgb=rgb.copy()
            rgb[137:161,46:70,:]=237
        output,volt,signal=model.tick(rgb,volt)
        assert np.isfinite(output).all()
        cut+=int(not signal)
        path.append(output)
        peak=int(np.argmax(volt.field))
        marks.append(peak)
        x,y,p=map(float,output)
        frame=d.tick(x,y,p)
        if held and p<=.35:
            tick=step
            held=False
            break
        if not held and p>=.65:
            first=step
            held=True
    # The action window has ended. The evaluator alone advances an echo
    # clock. A held input on expiry is a failure and is never released
    # into a successful contact. No keyboard or operating system exists.
    before=d.score()
    if tick:
        for _ in range(16):
            d.tick(0.,0.,0.)
    after=d.score()
    assert before["held"]==held
    return dict(down=first or 0,up=tick,ticks=len(path),cut=cut,first=marks[0],last=marks[-1],
                peak_switches=sum(a!=b for a,b in zip(marks,marks[1:])),
                misses=before["misses"],held=int(held),pending=before["outstanding"],edits=after["edits"],
                early=after["early_send"],send=int(after["submitted"] is not None),
                path=np.asarray(path,dtype=np.float32))


def run(f,kind,seed,root):
    assert not set(TEST+(REPEAT,))&set(PRACTICE)
    path=root/("v2porthole"+kind+str(seed))
    proof=json.loads((path/"fit.json").read_bytes())
    assert proof["kind"]==kind and proof["seed"]==seed and proof["steps"]==800
    assert sha256((path/"go.npz").read_bytes()).hexdigest()==proof["weights"]
    if (path/"result.json").exists():
        raise FileExistsError("keep completed comparison")
    with np.load(path/"go.npz",allow_pickle=False) as z:
        params={k:v for k,v in z.items()}
    actor=Controller(params,kind)
    result=[]
    paths=[]
    started=time.monotonic()
    for label,n,j,char,left,delay in examples():
        device=board(f,n,char,left,label!="standard",delay)
        info=execute(actor,device,label=="covered")
        trajectory=info.pop("path")
        paths.append(trajectory)
        # Only after the episode is over may the grader inspect the label.
        gold=f.center(device.keys[char])
        target=int(np.flatnonzero((CENTRES==gold).all(1))[0])
        valid=bool(info["up"] and info["edits"]==1 and not (info["held"] or info["send"] or info["misses"]))
        info.update(label=label,layout=n,query=j,side=left,delay=delay,
                    first_choice=int(info["first"]==target),last_choice=int(info["last"]==target),
                    landed=int(device._hit()==char),correct=int(valid and device.text==char),
                    swapped=int(valid and device.text==ALPHA[j^1]),
                    trial=sha256(trajectory.tobytes()).hexdigest())
        result.append(info)
        if len(result)%26==0:
            print(kind,seed,label,len(result),sum(q["correct"] for q in result[-26:]),
                  round(time.monotonic()-started,2),flush=True)
    arrays=path/"paths.npz"
    with arrays.open("xb") as f2:
        np.savez(f2,*paths)
    body=dict(kind=kind,seed=seed,weights=proof["weights"],fixture=__import__("visitkeys").FIXTURE,results=result,
              steps=0,desktop=False,seconds=time.monotonic()-started,limit=LIMIT,
              trajectories=sha256(arrays.read_bytes()).hexdigest(),code=sha256(Path(__file__).read_bytes()).hexdigest())
    tmp=path/"result.tmp"
    with tmp.open("x",encoding="utf8") as g:
        json.dump(body,g,allow_nan=False)
    tmp.rename(path/"result.json")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("kind",choices=("rc","gru"))
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("fixture",type=Path)
    cli.add_argument("root",type=Path)
    opt=cli.parse_args()
    run(reference(opt.fixture),opt.kind,opt.seed,opt.root)
