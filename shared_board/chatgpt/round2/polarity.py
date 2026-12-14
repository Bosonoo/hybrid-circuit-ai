"""DX. Read-only checks on the learned signed drive and internal aim. No drawing retries."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK, HERE, Codec, load_json, save_json
from train import clock, setup
from steadier import load_revision
from scenes import scene, mask
from world import input_hash, run_motion
from pen_lesson import KINDS, curves, sentence, PHRASES, WAIT, SEGMENTS
from sketch import load_sketch, StudioStream
from sketch_test import NEW
from joint import JointStream


def describe(v):
    a = v.flatten().cpu().numpy()
    return dict(median=float(np.median(a)),low=float(np.min(a)),high=float(np.max(a)),positive=int((a>0).sum()))


@torch.inference_mode()
def examine(name,c):
    seed = int(name[1])
    rng = np.random.default_rng(84711+seed)
    h = hashlib.blake2b(digest_size=12)
    device = "cpu"
    n = 384
    screen = scene(rng,n,True)
    want = rng.integers(3,size=n)
    frame = screen.raster(mask(want,np.ones(n,int)),device)
    goal,hand = [torch.tensor(z) for z in (screen.goals(want),screen.start)]
    statements = ["My favourite colour is green."]*n
    instructions = ["Go to the spot."]*n
    input_hash(h,screen,want,instructions+statements)
    j,meta = load_revision("joint",name,c,device)
    model = JointStream(j,c)
    line = dict(name=name,practice=meta["practice"],started=clock(),n=n,data=h.hexdigest())
    for k,q in [("statement",statements),("command",instructions)]:
        turn,eye = model.observe(q,frame=frame)
        model.generate(turn)
        line[k] = dict(mass=describe(eye.appearance[:,3]),drive=describe(eye.request))
    for k,drive in [("natural",eye.request),("positive",torch.ones_like(eye.request)),
                    ("negative",-torch.ones_like(eye.request))]:
        _,_,dist,move = run_motion(model,eye._replace(request=drive),turn.state,hand,goal,100)
        line[k] = dict(hits=int((dist<=1.5).any(1).sum()),quiet=int((~move.any(1)).sum()))
    s,meta = load_sketch(name,c,device)
    line["plan_practice"] = meta["practice"]
    pen = StudioStream(s,c)
    for k,group in [("familiar",PHRASES),("held",NEW)]:
        labels = np.tile(np.arange(7),len(group))
        q = [sentence(pattern,i) for pattern in group for i in range(7)]
        step,_ = pen.observe(q)
        pen.generate(step)
        on = step.state.link[:,0].bool().cpu().numpy()
        local = step.state.program[:,WAIT:WAIT+SEGMENTS+1,:2].cpu().numpy()
        error = np.median(np.linalg.norm(16.*(local-curves()[labels]),axis=2),axis=1)
        line[k] = dict(total=len(q),on=int(on.sum()),accurate=int((error<=1.).sum()),
                       together=int((on&(error<=1.)).sum()),median=float(np.median(error)),max=float(error.max()))
    line["ended"] = clock()
    save_json(WORK/f"DX_{name}_result.json",line)
    print(clock(),name,flush=True)


def render(export):
    folder = HERE/"results"/"DX"
    lines = ["DX | Commands, statements and the learned sign. No change to any drawing model.",
             "Run   signed command   statement  mass cmd/stmt  natural/+1/-1 /384  control /448  aims old/new  switch off old/new"]
    allrows = {}
    for a in "CG":
        grades = []
        for seed in "123":
            name = a+seed
            f = f"DX_{name}_result.json"
            if export:
                save_json(folder/f,load_json(WORK/f))
            row = allrows[name] = load_json(folder/f)
            old = load_json(folder.parent/"J1R"/f"J1R_{name}_world_result.json")
            dr = load_json(folder.parent/"D1R"/f"D1R_{name}_bench_result.json")
            ideal = load_json(folder.parent/"D1R"/f"D1R_{name}_control_result.json")["control"]
            assert row["practice"]==old["joint"]["meta"]["practice"]
            assert row["plan_practice"]==dr["meta"]["practice"]
            u,v = (row[k]["drive"]["median"] for k in ("command","statement"))
            x,y = (row[k]["mass"]["median"] for k in ("command","statement"))
            nat,pos,neg = (row[k]["hits"] for k in ("natural","positive","negative"))
            good,bad = (pos,neg) if u>0 else (neg,pos)
            prev,fresh = row["familiar"],row["held"]
            n = row["n"]
            assert n==384 and ideal["n"]==448
            grades.append(dict(D=abs(u-v)>=.5 and nat>=.9*n,P=good>=.9*n and bad<=.1*n,
                               M=(pos>=.9*n)==(ideal["made"]>=.9*ideal["n"]),
                               T=prev["together"]>=.9*prev["total"] and fresh["together"]>=.8*fresh["total"]))
            lines.append(f"{name}   {u:+10.5f}   {v:+10.5f}  {x:.3f}/{y:.3f}    {nat:3d}/{pos:3d}/{neg:3d}       "
                         f"{ideal['made']:4d}       {prev['together']}/{prev['total']} {fresh['together']}/{fresh['total']}"
                         f"       {prev['total']-prev['on']}/{fresh['total']-fresh['on']}")
        for k in grades[0]:
            b = [r[k] for r in grades]
            lines.append(f"{a} {k} {''.join('P' if z else 'F' for z in b)}  {'PASS RIGHT' if all(b) else 'FAIL WRONG'}")
    for seed in "123":
        assert allrows["C"+seed]["data"]==allrows["G"+seed]["data"]
    for name,positive in [("C1",False),("C2",False),("G1",True)]:
        ok = (allrows[name]["command"]["drive"]["median"]>0)==positive
        lines.append(name+" polarity "+("RIGHT" if ok else "WRONG"))
    text = "\n".join(lines)+"\n"
    if export:
        (folder/"digest.txt").write_text(text,encoding="utf-8",newline="\n")
    else:
        assert text==(folder/"digest.txt").read_text(encoding="utf-8")
    print(text)


if __name__=="__main__":
    if len(sys.argv)==1 or sys.argv[1]=="--export":
        render("--export" in sys.argv)
    else:
        setup("cpu")
        c = Codec(load_json(WORK/"practice.json"))
        for name in sys.argv[1:]:
            examine(name,c)
