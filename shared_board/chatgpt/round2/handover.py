"""JX. A controlled intervention in each part of the same message state."""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK, HERE, Codec, load_json, save_json
from train import clock, setup
from joint import JointStream, clip_speed
from steadier import load_revision
from scenes import COLOURS, TELL, CORRECT, scene
from world import chat_lines, colour_lines
from assess import has

N = 384
TALK = "What is my favourite colour?"
REACH = "Go to my favourite colour."


def answer_index(y):
    found = [i for i,v in enumerate(COLOURS) if has(y,v)]
    return found[0] if len(found)==1 else -1


def forks(model,st,rgb,initial,points,correct,alternate,stale):
    speech = model.live([TALK]*N,st)[0]
    said = np.array([answer_index(y) for y in speech])
    turn,eye = model.observe([REACH]*N,st,frame=rgb)
    model.generate(turn)
    state = turn.state
    pos = initial
    hold = torch.ones(N,3,device=model.device,dtype=torch.bool)
    for j in range(150):
        gate,v,state = model.net.tick(state,pos,eye,model.motor_fixed)
        pos = (pos+clip_speed(v)*(gate>0)[:,None]).clamp(0,127)
        if j>=140:
            hold &= torch.linalg.vector_norm(pos[:,None]-points,dim=-1)<=1.5
    chosen = torch.where(hold.any(-1),hold.long().argmax(-1),-1).cpu().numpy()
    row = dict(agreement=int(((said==chosen)&(said>=0)).sum()), no_word=int((said<0).sum()),
               no_hold=int((chosen<0).sum()))
    for key,target in [("own",correct),("donor",alternate),("stale",stale)]:
        row[key] = dict(said=int((said==target).sum()),reached=int((chosen==target).sum()),
                        both=int(((said==target)&(chosen==target)).sum()))
    return row


def grades(x):
    p = lambda group,key,out="both": 100*x[group][key][out]/N
    full = p("full","own")>=85 and p("donor","donor")>=85 and p("full","own")-p("erase","own")>=25
    same = full and p("matrix","donor")>=80 and max(p(k,"donor") for k in ("voltage","intention"))<=10
    separate = min(p("matrix","donor","said"),p("matrix","own","reached"),
                   p("intention","own","said"),p("intention","donor","reached"))>=80
    return {"F":full,"M":same,"O":separate}


@torch.inference_mode()
def run(name,c,ordinary,device):
    print(clock(),name,flush=True)
    net,meta = load_revision("joint",name,c,device)
    model = JointStream(net,c)
    rng = np.random.default_rng(577003+int(name[1]))
    record = dict(name=name,started=clock(),n=N,practice=meta["practice"])
    h = hashlib.blake2b(digest_size=12)
    old,own,donor = rng.random((N,3)).argsort(1).T
    st = None
    for lines in (colour_lines(TELL,old)*2,colour_lines(CORRECT,np.concatenate((own,donor)))):
        h.update("\n".join(lines).encode())
        st = model.live(lines,st)[1]
    for t in range(1,25):
        prompts = chat_lines(rng,ordinary,N)*2
        h.update("\n".join(prompts).encode())
        st = model.live(prompts,st)[1]
        if t not in (1,8,24):
            continue
        rows = {}
        screen = scene(rng,N,True)
        for x in screen:
            h.update(x.tobytes())
        frame = screen.raster(np.ones((N,3),bool),device)
        points,initial = (torch.tensor(x,device=device,dtype=torch.float32) for x in (screen.xy,screen.start))
        this,other = [type(st)(*(x[s] for x in st)) for s in (slice(0,N),slice(N,None))]
        changes = dict(full=this,donor=other,erase=None)
        for k in ("matrix","voltage","intention"):
            changes[k] = this._replace(**{k:getattr(other,k)})
        for key,altered in changes.items():
            rows[key] = forks(model,altered,frame,initial,points,own,donor,old)
        record[str(t)] = rows
    record.update(ended=clock(),data=h.hexdigest())
    save_json(WORK/f"JX_{name}_result.json",record)
    print(clock(),name,"done",flush=True)


def report(export):
    folder = HERE/"results"/"JX"
    rows = {}
    for a in "CG":
        for seed in "123":
            k = a+seed
            f = f"JX_{k}_result.json"
            if export:
                save_json(folder/f,load_json(WORK/f))
            r = rows[k] = load_json(folder/f)
            base = load_json(folder.parent/"J1R"/f"J1R_{k}_world_result.json")
            assert r["n"]==N and r["practice"]==base["joint"]["meta"]["practice"]
    assert all(rows["C"+s]["data"]==rows["G"+s]["data"] for s in "123")
    lines = ["JX. Counts /384 paired histories. M = both plastic matrices. Z = command. V = language.",
             "Run gap   full own said/hand/both   agree   donor both   erase both | donor after M said/hand/both   after Z   after V"]
    def triple(x):
        return "/".join(f"{x[k]:3d}" for k in ("said","reached","both"))
    for k,r in rows.items():
        for t in ("1","8","24"):
            a = r[t]
            lines.append(f"{k}  {t:>2s}        {triple(a['full']['own'])}       {a['full']['agreement']:3d}         "
                         f"{a['donor']['donor']['both']:3d}         {a['erase']['own']['both']:3d}       "
                         +"   ".join(triple(a[m]["donor"]) for m in ("matrix","intention","voltage")))
    for arm in "CG":
        for key,ts in [("F",("1","8","24")),("M",("1","8","24")),("O",("1",))]:
            for t in ts:
                verdict = [grades(rows[arm+s][t])[key] for s in "123"]
                pred = arm=="C" and t=="1" and key in ("F","O")
                lines.append(f"{arm} {key}{t}  {''.join('P' if x else 'F' for x in verdict)}  "
                             f"{'PASS' if all(verdict) else 'FAIL'}  {'RIGHT' if pred==all(verdict) else 'WRONG'}")
    text = "\n".join(lines)+"\n"
    if export:
        (folder/"digest.txt").write_text(text,encoding="utf-8",newline="\n")
    else:
        assert text==(folder/"digest.txt").read_text(encoding="utf-8")
    print(text)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="*")
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--export",action="store_true")
    args = ap.parse_args()
    if args.names:
        setup(args.device)
        c = Codec(load_json(WORK/"practice.json"))
        ordinary = [x["q"] for x in load_json(WORK/"panels.json")["test"] if x["set"]=="new pairing"]
        for name in args.names:
            run(name,c,ordinary,args.device)
    else:
        report(args.export)
