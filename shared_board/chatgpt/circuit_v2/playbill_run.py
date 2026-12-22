"""PLAYBILL. Cross all course and test question variants with each frozen deposit."""
from pathlib import Path
from collections import defaultdict
import torch
import time
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import limelight_fit as lab
from limelight_fit import task,wire,signature,digest,store,source,read,previous,PARENTS,N,sheets,ascii_light
from inset_cell import GAIN,DIGITS
from torch.nn import functional as F

WIDE=24
HELD=12
GROUP=WIDE+HELD
SOURCES=("playbill_run","limelight_fit","limelight_cell","limelight_cases","inset_cell","recto_cases")


def questions(role):
    return [task.ask(role,k,held) for held,n in [(False,WIDE),(True,HELD)] for k in range(n)]


def protocol():
    train=set(x["query"] for x in task.train())
    for k in task.TASKS:
        ask=questions(k)
        assert len(set(ask))==GROUP and set(ask[:WIDE])<=train and not set(ask[WIDE:])&train
    return signature([task.seal(),WIDE,HELD,[questions(k) for k in task.TASKS]])


def folder(h,a,i):
    return h/("v2playbill"+a+str(i))


def settings(h,a,i,get=read):
    p=lab.folder(h,a,i)
    assert get(p/"settings.json")==lab.config(h,a,i,get)
    assert get(p/"restart.json")==lab.proof(p,get(p/"result.json"))
    return dict(actor=a,seed=i,parent=digest(p/"restart.json"),prompt=protocol(),
        modes=list(task.HOLD),code={n:digest(Path(__file__).with_name(n+".py")) for n in SOURCES},
        queries=GROUP,torch=str(torch.__version__))


def pack(flags):
    assert flags.shape==(N,GROUP)
    return [sum(1<<k for k,v in enumerate(bits) if v) for bits in flags.tolist()]


def selected(part,n):
    return n%WIDE if part=="known" else WIDE+n%HELD


def unique_hit(score,y):
    """Require the target to beat all other raw currents including a tied stop."""
    top=score.gather(-1,y[...,None])
    z=score.scatter(-1,y[...,None],-torch.inf)
    return top.squeeze(-1)>z.max(-1).values


def measurements(net,bank,queries,eye,targets):
    # The field does not see the examiner's targets. Its query uses all 32
    # rows unmodified. Grading only needs output up to the desired stop.
    groups=[]
    picks=[]
    readings=[]
    on=(targets>0).sum(1)
    end=int(on.max())
    for k in range(0,GROUP,6):
        q=queries[k:k+6]
        y=net.attend(bank.repeat_interleave(6,0),q.repeat(N,1,1))
        readings.append(y.value[:,:end])
        val,idx=y.evidence.topk(2,1)
        pos=idx[:,0].reshape(N,6)
        picks.append(pos)
        groups.append(val[:,0].gt(val[:,1]).reshape(N,6))
    where=torch.cat(picks,1)
    strongest=eye.pieces[torch.arange(N)[:,None],where]
    good=strongest.eq(targets[:,None]).all(-1)&torch.cat(groups,1)&on[:,None].gt(0)
    decisions=[]
    for y in readings:
        logits=GAIN*F.linear(y,net.alphabet)
        ref=targets[:,:end].repeat_interleave(6,0)
        hit=unique_hit(logits,ref)
        decisions.append((hit|ref.eq(0)).all(-1).reshape(N,6))
    real=torch.cat(decisions,1)&on[:,None].gt(0)
    return pack(real),pack(good)


@torch.no_grad()
def examine(h,a,i):
    root=lab.folder(h,a,i)
    cfg=read(root/"settings.json")
    writer,lights,tiles=previous.world(h,a,i,"open")
    nets={m:lab.restore(h,a,i,cfg,m) for m in task.HOLD}
    qs={k:sheets([writer.pins.encode(ascii_light(q)) for q in questions(k)]).x for k in task.TASKS}
    out=[]
    for part in task.SETS:
        pages=task.challenge(part)
        recorded={}
        for m in task.HOLD:
            old=read(root/(m+"_exam.json"))[part]
            recorded[m]={(t["j"],t["side"],t["what"]):t for t in old}
        for j0 in range(0,len(pages),N):
            rows=pages[j0:j0+N]
            manuscript=[u["page"] for u in rows]
            display=source.Display(lights,tiles,0,[manuscript,manuscript])
            eye=sheets([writer.pins.encode(display.read("own",j)) for j in range(N)])
            targets={}
            for k in task.TASKS:
                targets[k]=torch.zeros(N,DIGITS,dtype=torch.long)
                for j,x in enumerate(rows):
                    t=writer.pins.lexeme(ascii_light(x[k]))+[3]
                    assert len(t)<=DIGITS
                    targets[k][j,:len(t)]=torch.tensor(t)
            for m,net in nets.items():
                bank=net.deposit(wire.surface(eye.x,m),eye.pieces)
                for k in task.TASKS:
                    text,point=measurements(net,bank,qs[k],eye,targets[k])
                    for j,x in enumerate(rows):
                        old=recorded[m][x["j"],x["side"],k]
                        assert old["input"]==signature(x) and old["rendered"]==display.info["own",j]["exact"]
                        b=selected(part,x["j"])
                        assert questions(k)[b]==x["questions"][k]
                        assert old["spelling"]==(text[j]>>b)&1
                        assert old["strongest"]==(point[j]>>b)&1
                        out.append(dict(panel=part,mode=m,j=x["j"],side=x["side"],task=k,
                            exact=text[j],focus=point[j],earlier=b,visible=old["rendered"]))
        print(a,i,part,len(out),flush=True)
    return out


def totals(rows):
    by={(r["panel"],r["mode"],r["j"],r["side"],r["task"]):r for r in rows}
    assert len(rows)==len(by)==6912
    out=[]
    for part in task.SETS:
        for mode in task.HOLD:
            for key in ("exact","focus"):
                for k in (*task.TASKS,"all"):
                    values=[]
                    for j in range(48):
                        bits=(1<<GROUP)-1
                        for role in task.TASKS if k=="all" else [k]:
                            for d in (0,1):
                                v=by[part,mode,j,d,role][key]
                                assert 0<=v<(1<<GROUP)
                                bits &= v
                        values.append(bits)
                    for q,first,n in [("practice",0,WIDE),("held",WIDE,HELD)]:
                        counts=[((x>>first)&((1<<n)-1)).bit_count() for x in values]
                        out.append(dict(panel=part,mode=mode,measure=key,task=k,questions=q,
                             forms=n,pairs=48,always=counts.count(n),never=counts.count(0),
                             varies=sum(0<t<n for t in counts),mean=sum(counts)/n,hits=sum(counts)))
    return out


def compare(a,b,c,d):
    # A,B same page layout with practice versus held wording. C,D new layout.
    delta=((a-c)+(b-d))/2
    gap=((a-b)+(c-d))/2
    return dict(layout=delta,question=gap,page_led=int(delta>=8 and delta>=2*max(0,gap)),
                cue_led=int(gap>=8 and gap>=2*max(0,delta)))


def judgement(summary):
    entries={(u["panel"],u["mode"],u["questions"]):u for u in summary
             if u["measure"]=="exact" and u["task"]=="all"}
    return {m:compare(*(entries[v,m,k]["mean"] for v in ("known","new") for k in ("practice","held")))
            for m in task.HOLD}


def finish(cfg,rows):
    table=totals(rows)
    return dict(config=signature(cfg),trials=signature(rows),summary=table,results=judgement(table))


def proof(p,doc):
    return dict(source=digest(p/"result.json"),grid=digest(p/"grid.json"),result=signature(doc["results"]))


def run(h,a,i,k,restart):
    assert k=="open"
    tick=time.monotonic()
    cfg=settings(h,a,i)
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    lab.put(p/"settings.json",cfg,restart)
    rows=examine(h,a,i)
    doc=finish(cfg,rows)
    lab.put(p/"grid.json",rows,restart)
    lab.put(p/"result.json",doc,restart)
    if restart:
        lab.put(p/"restart.json",proof(p,doc),False)
    print("PLAYBILL",a,i,restart,round(time.monotonic()-tick,2),doc["results"]["timely"])


if __name__=="__main__":
    run(**previous.args())
