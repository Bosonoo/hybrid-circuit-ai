"""A diagnostic branch cannot type, move the pointer or change the scored run."""
from pathlib import Path
import copy
from hashlib import sha256
from shutil import disk_usage
import struct
import sys
import time
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import clauseway_cases as study
import samewindow_run as sw
from samewindow_run import pc,c,start,settle,audit_action,read,store,digest,stamp
from daybook_cell import sample
from flydesk_cell import visible
from paperkey_cell import line,textof
from bookplate_cell import State

LOCK="88c0ff72c6c0811207befbcf4ea59ac4a8ec761912fbdc66e439afdfc584990a"


def folder(h,a,i):
    return h/("v2clausewayclock"+a+str(i))


def config(h,a,i):
    conf,args=sw.configuration(h,a,i)
    base=sw.folder(h,a,i)
    assert study.lock()==LOCK and read(base/"settings.json")==conf
    assert read(base/"restart.json")["main"]==digest(base/"result.json")
    cfg=dict(actor=a,seed=i,source=digest(base/"result.json"),card=LOCK,script={
        k:digest(Path(__file__).with_name(k+".py"))for k in
        ("clauseway_cases","clauseway_clock","inkwell_cell","samewindow_run","patchcord_cell","daybook_cell")})
    return cfg,conf,args


def decode(port,scores,state,advance,rng,greedy):
    assert scores.shape==(1,4096)
    pieces=[]
    probability=[]
    out=[]
    for _ in range(study.LIMIT):
        k,rng=sample(scores[0],rng,port.mask)
        # Match inkwell_cell.select. Keep the sampler clock even on greedy turns.
        if greedy:k=int(scores[0].masked_fill(~port.mask,-torch.inf).argmax())
        # Diagnostic probabilities retain the 0.60 scale on both schedules.
        p=(scores[0].double().masked_fill(~port.mask,-torch.inf)/.60).softmax(-1)
        probability.append((float(p[k]),float(p[3]),float(p.max()),int((p>p[k]).sum())+1))
        pieces.append(k)
        if k==3:break
        out.append(visible(port,k))
        z,state=advance(torch.tensor([[k]]),state)
        scores=z[:,0]
    return "".join(out),pieces,probability


def raw(desk,text,body,rng,greedy):
    author=desk.net.writer
    if body is None:
        _,body=author.reader.net(torch.tensor([[0]]))
    _,stage=author.proposed(body,[text])
    scores,active,_=stage
    return decode(desk.port,scores,active,author.reader.net,rng,greedy)


def integrated(desk,body):
    if body.choice not in (0,1):return None
    page=copy.deepcopy(body.page)
    state=page.language
    first,live=desk.net(torch.tensor([[2]]),state)
    return decode(desk.port,first[:,0],live,desk.net,page.rng,not bool(live[-1][0][0]))


def take_current(record,actor,body):
    # Detect the single state change after the writer has read Files.
    assert record["outputs"]["current"] is None and body.viewed
    record["outputs"]["current"]=integrated(actor.hand.desk,body)


def observe(actor,world,s,t,text,y,goal,prior,script,site,profession="clerk",item="mirror"):
    before=sw.snap.identity(s,world)
    desk=actor.hand.desk
    rgb=world.frame()
    glyphs=line(desk.w,rgb,68)
    assert glyphs is not None and textof(glyphs)==text
    page=s.body.page
    # The extra two components are the word contact and display record.
    x=copy.deepcopy(page.language[:-2]) if page.language else None
    base=raw(desk,textof(glyphs),x,page.rng,bool(page.language))
    fresh=raw(desk,textof(glyphs),None,page.rng,bool(page.language))
    if x is None:assert base==fresh
    current=integrated(desk,t.body)
    # Take a new read from the exact pre-contact state with Files disabled.
    other=copy.copy(desk)
    other.deny=True
    old=copy.deepcopy(s.body)._replace(choice=-1,first=-1,closed=0,viewed=False)
    nolook=other.take(rgb,State(*old[:-1]))
    bypass=integrated(other,nolook)
    if t.body.choice!=3:assert current==bypass
    assert before==sw.snap.identity(s,world)
    return dict(script=script,site=site,plan=pc.verdict(t.body),files=int(t.body.choice==3),
                route=int(pc.verdict(t.body)==y),wanted=y,tag=goal,prior=prior,q=text,
                profession=profession,item=item,
                outputs=dict(base=base,fresh=fresh,current=current,without=bypass))


def common(a,b):
    if a is None or b is None:return -1
    for k,(x,y) in enumerate(zip(a[1],b[1])):
        if x!=y:return k
    return min(len(a[1]),len(b[1]))


def score(raw,real=None):
    q,goal,prior=raw["q"],raw["tag"],raw["prior"]
    out=raw["outputs"]
    data={}
    for k,z in out.items():
        if z is None:
            data[k]=None
            continue
        text,ids,dens=z
        mark=study.grade(q,goal,text,prior,raw["profession"],raw["item"])
        if ids[-1]!=3 and mark["content"]==1:mark["content"]=0
        delivered=-1
        if real is not None and real["sent"]:
            if real["destination"]==0:text=prior+text
            delivered=int(sha256(text.encode()).hexdigest()==real["receipt"])
        data[k]=dict(**mark,done=int(ids[-1]==3),count=len(ids),first_stop=dens[0][1],
            first_p=dens[0][0],first_rank=dens[0][3],equal=delivered,trace=stamp([ids,dens]),
            prefix=common(out["base"],z),identical=int(z[1]==out["base"][1]))
    a=data["current"]
    if real is not None and real["sent"] and a and a["done"]:
        assert a["equal"]==1,("difference",raw["script"],raw["site"],a["count"])
    return dict(**{n:raw[n]for n in ("script","site","plan","files","route","wanted")},outputs=data,
                sent=-1 if real is None else real["sent"],
                turn=-1 if real is None else real["correct"],
                delivered=-1 if real is None else real["delivery"])


def replay(actor,s,w,d,rows):
    # Follow the original loop with readings on detached branches only.
    def save(*_):
        pass
    assert s.ticks==w.time
    while d["phase"]!="done":
        if d["phase"] in ("idle","gap") and d["todo"]==0:
            start(s,w,d)
            if d["phase"]=="done":
                break
        phase=d["phase"]
        raw,t=actor.tick(w.frame(),s)
        if phase=="input":
            if not d["row"]["turns"]:
                task=study.old.SITES[d["j"]][0]
                text,y,goal=c.PLANS[task][d["site"]]
                rows.append(observe(actor,w,s,t,text,y,goal,w.note,task,d["site"]))
            elif t.body.viewed and not s.body.viewed and rows[-1]["files"]:
                take_current(rows[-1],actor,t.body)
        for a in (raw.drive,raw.accepted):
            assert a.shape==(3,) and np.isfinite(a).all() and np.linalg.norm(a[:2])<=6.0001 and 0<=a[2]<=1
        if phase=="input":
            audit_action(actor,s,w,d,raw,t)
        else:
            d["idle"]+=1
            d["extra"]+=int(np.any(raw.accepted))
            d["clockfail"]+=int(pc.fingerprint(s.body.page)!=pc.fingerprint(t.body.page) and phase!="ack")
        w.apply(raw.accepted,raw.withdraw)
        assert w.time==t.ticks==s.ticks+1
        blob=struct.pack("<7d5i",*raw.drive,*raw.accepted,raw.confidence,
                         int(raw.withdraw),w.edge,int(w.down),t.phase,w.opened)
        d["chain"]=sha256(bytes.fromhex(d["chain"])+blob).hexdigest()
        s=t
        if phase=="input":
            settle(s,w,d)
        elif phase=="ack":
            assert w.done and w.time==s.ticks
            w.rest()
            d.update(phase="gap",site=d["site"]+1,todo=c.GAP)
        else:
            d["todo"]-=1
        if save is not None and d["save_tick"]<0 and d["phase"]!="done":
            # Odd sites have a visible 16-tick echo delay. Prefer a pending
            # letter there. Even sites prefer real held pressure. Keep a
            # fallback for completely quiet or late first gestures.
            mode="echo" if w.pending else ("down" if w.down and d["j"]%2==0 else
                  ("quiet" if w.time>=c.PAUSE and d["phase"]!="input" and d["site"]>=2 else ""))
            if mode:
                d.update(save_tick=s.ticks,save_type=mode)
                save(s,w,d)
    return s,w,d



def exact(actor,atlas,h,a,i,j):
    p=sw.folder(h,a,i)
    old=read(sw.file(p,j))
    assert digest(sw.file(p,j))==read(p/"result.json")["visits"][j]
    cases=[]
    result=sw.totals(*replay(actor,*sw.initial(atlas,actor,i,j),cases))
    assert result==old["score"]
    assert len(cases)==len(result["actions"])
    return [score(r,b)for r,b in zip(cases,result["actions"],strict=True)]


def unfamiliar(actor,atlas,i):
    rows=[]
    for j,(label,q,y,goal,job,obj)in enumerate(study.NEW):
        s,w,_=sw.initial(atlas,actor,i,0)
        for _ in range(c.PRE):
            cmd,s=actor.tick(w.frame(),s)
            w.apply(cmd.accepted,cmd.withdraw)
        w.announce(q)
        cmd,t=actor.tick(w.frame(),s)
        sw.branches.twin(actor,s,w,cmd,t)
        row=observe(actor,w,s,t,q,y,goal,"",4,j,job,obj)
        rows.append(score(row))
    return rows


@torch.no_grad()
def run(h,a,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize and phase in ("check","pilot","run","replay")
    assert disk_usage(h).free>15*2**30
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg,base,args=config(h,a,i)
    actor,atlas=sw.build(h,a,i,args)
    p=folder(h,a,i)
    if phase=="check":
        sw.check(actor,atlas,i)
        return
    p.mkdir(exist_ok=True)
    seal=store(p/"settings.json",cfg)
    again=phase=="replay"
    if again:assert (p/"result.json").is_file()
    order=[0,12]if phase=="pilot"else [*study.VISITS,16]
    if again:order=order[::-1]
    for j in order:
        assert disk_usage(h).free>12*2**30
        target=p/("case%02d.json"%j)
        if not again and target.exists():continue
        if again:assert target.is_file()
        t=time.monotonic()
        rows=exact(actor,atlas,h,a,i,j)if j<16 else unfamiliar(actor,atlas,i)
        store(target,dict(rows=rows,seal=seal))
        print(a,i,phase,j,"route",sum(r["route"]for r in rows),"sent",sum(r["sent"]==1 for r in rows),
              "answers",[sum((r["outputs"][m]or{}).get("content")==1 for r in rows)for m in study.ARMS],
              "seconds",round(time.monotonic()-t,2),flush=True)
    assert pc.early.book.checksum(actor.hand.desk.net.writer.reader.net)==args[0]["arms"]["stream"]["parent"]
    if phase!="pilot":
        entries=[p/("case%02d.json"%j)for j in (*study.VISITS,16)]
        assert all(read(f)["seal"]==seal for f in entries)
        summary=dict(seal=seal,files=[digest(f)for f in entries])
        mark=store(p/"result.json",summary)
        if again:
            store(p/"restart.json",dict(mark=mark,sequence=order))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),sys.argv[4])
