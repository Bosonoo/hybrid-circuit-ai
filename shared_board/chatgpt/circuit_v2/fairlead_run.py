"""FAIRLEAD. Ask from the same live mixed bank, without an examiner address."""
from pathlib import Path
import time,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fairlead_fit as train
import fairlead_cell as cell
import fairlead_cases as cases
from fairlead_fit import torch,read,save,pin,fingerprint,sha,DECK,ARMS,place,guard,setup
from fairlead_cases import SHAPE,ORDERS,N,tables,prefix
from trimtab_run import old
from viaductr_fit import lab

MODES=("still","still_cut","across","across_cut")
GRADES=("near","far","near2","far2","cancel","absent","prior","story","later")


def code():
    return dict(base=pin(train.code()),run=sha(Path(__file__)))


def order(seq,rev):return seq[::-1]if rev else seq


def anticipate(stack,nets,cur,lines,rev):
    """One message. No annotations, question ID, turn number or next message."""
    seen=stack.surface.lines(lines)
    memory=cur[0]
    obs=cell.observe(stack.layer,seen,memory)
    after,original=stack.contact(cur,seen)
    oldchoice=original[5][0].argmax(1)
    info={}
    for m in order(MODES,rev):
        pred=cell.retrieve(nets[m.split("_")[0]],stack.head.quality,obs,memory,seen,m.endswith("_cut"))
        decision,rank,site,q,sequence,quality,length,cost,y=pred
        action=decision.argmax(1)
        # This is the output of the internal contacts only. No environmental guard.
        quiet=action.eq(1)|(action.eq(0)&oldchoice.eq(1))
        blank=quiet|(action.ge(2)&length.eq(0))
        info[m]=dict(answer=action,position=site.argmax(1),scope=rank.argmax(1),ask=q,volume=sequence,
             steps=length,spent=cost,quality=quality,picked=y,still=quiet,no_value=blank,
             gap=torch.round(decision.topk(2).values.diff(dim=-1).squeeze(-1)*(-1.e6)).long())
    return after,original,oldchoice,info


def scores(stack,visit,rev):
    s=stack.surface
    rows=list(visit.keys())
    assert len(rows)in (7,9)
    result={};written={}
    for k in order(sorted(rows),rev):
        after,source,oldchoice,items=visit[k]
        win=old.decode(s,source[1][0])
        written[k]=dict(state=fingerprint(after),original=oldchoice,words=win,info=items)
    return written


def examine(stack,nets,panel,d,where,rev):
    deck=tables(panel,d)
    s=stack.surface
    cues=[prefix(row,where)for row in deck]
    cur=stack.empty(N)
    opening={m:[]for m in MODES};prior=[]
    signatures=[]
    for lines in zip(*cues,strict=True):
        cur,_,oldchoice,choice=anticipate(stack,nets,cur,lines,rev)
        signatures.append(fingerprint(cur))
        prior.append(oldchoice.eq(1))
        for m in MODES:opening[m].append(choice[m]["still"])
    memory=cur[0]
    assert memory.abs().max()<=1. and memory.isfinite().all()
    anchor=fingerprint(cur)
    def ask(state,lines):return anticipate(stack,nets,state,lines,rev)
    questions=[(*row[5],*row[6:9])for row in deck]
    branch={}
    for k in order(tuple(range(8 if where!="alone"else 7)),rev):
        if k<7:branch[k]=ask(cur,[x[k]for x in questions])
        else:
            branch[k]=ask(cur,[x[2]for x in deck])
            branch[k+1]=ask(branch[k][0],[x[3]for x in deck])
    assert anchor==fingerprint(cur)
    # Examine only after all live decisions. No examiner output drives a future query.
    evidence=scores(stack,branch,rev)
    route=[r[9]for r in deck]
    key=s.lines([x[0]for x in route])[1][:,0,:cell.KEY]/8.
    path,stop=cell.access(stack.head.quality,memory,key)
    length=(stop>0.).long().cumprod(1).sum(1)
    correct=[s.desired([x[a]for x in route])for a in range(1,d+1)]
    addressed=lab.success(lab.decode(stack.f,path[:,:d]),torch.stack(correct,1))
    path_ok=addressed.all(1)&length.eq(d)
    assert anchor==fingerprint(cur)
    direct=torch.stack(prior,1).all(1)
    assert torch.all((correct[0]!=correct[-1]).any(1))
    for k in range(4):
        assert all(cases.label(t[k],2+k%2)>=0 for t in questions)
    if where!="alone":
        role=old.yes(s,evidence[7]["words"],[q[10][0]for q in deck])
        back=old.yes(s,evidence[8]["words"],[q[10][1]for q in deck])[:,2]
    else:
        role=torch.ones((N,3),dtype=torch.bool)
        back=role[:,0]
    packets={}
    for m in order(MODES,rev):
        probes=[]
        ready=torch.stack(opening[m],1).all(1)
        for k in range(4):
            u=evidence[k]["info"][m]
            wanted=k%2
            goal=correct[-1 if wanted else 0]
            other=correct[0 if wanted else -1]
            step=d if wanted else 1
            # Address can be sensible even if the full reply is wrong. Reuse the
            # real selected path to quantify stopping and the scope decision.
            name=lab.decode(stack.f,u["picked"])
            read=lab.decode(stack.f,u["volume"][:,step-1])
            alternate=evidence[k^1]["info"][m]
            swapped=lab.decode(stack.f,alternate["picked"])
            expect=torch.tensor([cases.position(t[k],r[0])for t,r in zip(questions,route,strict=True)])
            active=torch.tensor([cases.label(t[k],2+wanted)for t in questions])
            which=u["answer"]==2+wanted
            right=lab.success(name,goal)&u["steps"].gt(0)
            full=which&right&u["steps"].eq(step)
            # Old is the inherited current without a new decision. Slot 2/3/4
            # denotes item, immediate or indirect spelling. Unmarked = no credit.
            chosen=evidence[k]["original"]-2
            oldwords=evidence[k]["words"]
            echo=oldwords[torch.arange(N),chosen.clamp(0,2)]
            base=lab.success(echo,goal[:,:echo.size(-1)])&chosen.ge(0)&goal[:,echo.size(-1):].eq(-100).all(1)
            probes.append(dict(intent=which,selected=u["position"].eq(expect),scope=u["scope"].eq(active),
               best=addressed[:,step-1],ideal=lab.success(read,goal),hops=u["steps"],cost=u["spent"],
               depth=u["steps"].eq(step),name=right,complete=full,opposite=lab.success(name,other)&u["steps"].gt(0),
               opposed=lab.success(swapped,other)&alternate["steps"].gt(0),baseline=base,confidence=u["gap"]))
        y=[evidence[k]["info"][m]for k in range(len(branch))]
        def preserved(k):return y[k]["answer"].eq(0)
        yes=torch.ones_like(ready)
        story=preserved(7)if where!="alone"else yes
        later=preserved(8)if where!="alone"else yes
        fields=role.all(1)
        use=story&later&fields&back
        active=torch.stack([p["complete"]for p in probes],1)
        whole=active.all(1)&y[4]["still"]&y[5]["no_value"]&preserved(6)&ready&use
        flags=dict(opening=ready,prior_open=direct,examiner=path_ok,trace=addressed.all(1),
               available=length.eq(d),stop=y[4]["still"],avoid=y[5]["no_value"],decline=y[5]["still"],
               prior=preserved(6),tool=role[:,0],person=role[:,1],place=role[:,2],triple=fields,retell=back,
               handoff=story,later=later,use=use,route=active.all(1),whole=whole)
        proof=[]
        for j in range(N):
            proof.append(dict(j=j,link=deck[j][0],case=pin(deck[j]),memory=fingerprint(memory[j]),
              observation=pin(cues[j]),
              scores={k:int(v[j])for k,v in flags.items()},
              checks=[{k:int(v[j])for k,v in probe.items()}for probe in probes],
              actions=[int(o["answer"][j])for o in y],missing=int(length[j]),seen=int(addressed[j].sum())))
        packets[m]=proof
    assert anchor==fingerprint(cur)
    return dict(panel=panel,depth=d,place=where,inputs=signatures,anchor=anchor,
      ending=[evidence[k]["state"]for k in range(len(branch))],responses=fingerprint(evidence),data=packets)


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")
    t=time.monotonic()
    d=place(h,i)
    guard(h,t)
    floor=train.Floor(h,out,i)
    nets={}
    model={}
    for a in ARMS:
        net,r=train.load(h,i,a)
        assert r["cfg"]["source"]==floor.mark
        nets[a]=net
        model[a]=fingerprint(net.state_dict())
    cfg=dict(seed=i,code=code(),model=model,base=floor.mark,deck=DECK,engine=str(torch.__version__))
    dst=d/(phase+".json")
    if dst.exists():
        val=read(dst)
        assert val["proof"]["cfg"]==cfg and pin(val["proof"])==val["stamp"]
        if phase=="repeat":assert val["proof"]==read(d/"exam.json")["proof"]
        return
    reverse=phase=="repeat"
    data={}
    for p,depth in order(SHAPE,reverse):
        for k in order(ORDERS,reverse):
            data[p,depth,k]=examine(floor,nets,p,depth,k,reverse)
            guard(h,t)
        print("FAIRLEAD",i,phase,p,depth,round(time.monotonic()-t,1),flush=True)
    assert model=={a:fingerprint(net.state_dict())for a,net in nets.items()}
    assert floor.digest()==floor.mark["weights"]
    proof=dict(cfg=cfg,blocks=[data[p,d,k]for p,d in SHAPE for k in ORDERS])
    if reverse:assert proof==read(dst.parent/"exam.json")["proof"]
    save(dst,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-t))


if __name__=="__main__":
    setup()
    for v in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(v),sys.argv[3])
