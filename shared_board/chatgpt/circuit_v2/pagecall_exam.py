"""PAGECALL. Sealed alternatives and counterfactual scoring. No learned update at exam."""
from pathlib import Path
import sys
from hashlib import sha256
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pagecall_cases as task
import pagecall_cell as cell
from sourcebook_exam import observe,body,FIELDS,unfold


def before(net,trials,condition):
    """Only the actual narrative and queries. No file, question order tag or possible answer."""
    history=[t.history for t in trials]
    n=len(history)
    s=net.empty(n)
    for j,lines in enumerate(zip(*history,strict=True)):
        x,y=observe(lines)
        if j==0 and condition=="cold":
            # For a legacy opening only the boundary remains. No spelt content or cue.
            x=torch.zeros_like(x)
            y=torch.zeros_like(y)
        s,_,_=net.tick(x,y,body.OWNER if j else body.SELF,s)
        if j==0:
            if condition in ("missing","quarter"):
                s=s._replace(values=s.values*(.25 if condition=="quarter" else 0.))
            if condition=="opposite":
                # Examiner reverses the signs needed to exchange the observed first
                # spelling with another opening. No sign or magnitude cue is provided.
                names=[body.symbols(x)[0] for x in lines]
                delta=np.stack([body.voltage(name)*body.voltage(names[(i+2)%n]) for i,name in enumerate(names)])
                moved=s.values*torch.from_numpy(delta)[:,None]
                assert torch.equal(moved.abs(),s.values.abs())
                s=s._replace(values=moved)
    questions=torch.from_numpy(np.stack([body.features(t) for row in trials for t in row.questions]))
    states=unfold(s,5)
    p=net.decide(net.sense(questions)[0],states)
    v=torch.bmm(p[:,None,2:],states.values).squeeze(1)
    return p,v


def spell(v):
    return [body.letters(t) for t in v.numpy()]


def score_options(net,trials,p,v):
    # Only after all choices. The evaluator obtains both file outcomes for
    # counterfactual grading. No display spelling can alter a recorded vote.
    route=net.route(p)
    goals=[w for row in trials for w in row.target]
    view=spell(net.inspect(*observe([r.shown for r in trials])))
    moved=spell(net.inspect(*observe([r.twin for r in trials])))
    direct=spell(v)
    prior=[("" if i==0 else view[j//5] if i==1 else direct[j]) for j,i in enumerate(route.tolist())]
    current=torch.tensor([x==y and (j%5!=3 or int(route[j])==1)
               for j,(x,y) in enumerate(zip(prior,goals,strict=True))])
    answer=torch.tensor([view[j//5]==target for j,target in enumerate(goals)])
    follow=torch.tensor([view[k]==r.target[0] and moved[k]==r.alternative and r.alternative!=r.target[0]
                  for k,r in enumerate(trials)]).repeat_interleave(5)
    return current,answer,follow


def teach(net,seed):
    log=[]
    count=0
    for trials in task.practice(seed):
        count+=len(trials)
        for label in ("intact","missing"):
            p,v=before(net,trials,label)
            current,answer,_=score_options(net,trials,p,v)
            active=net.route(p)==2
            log.append((p[active],v[active],(answer.double()-current.double())[active]))
    assert count==512
    p,v,y=[torch.cat(a,0) for a in zip(*log,strict=True)]
    rng=torch.Generator().manual_seed(task.SALT+1849*seed)
    shuffled=y[torch.randperm(len(y),generator=rng)]
    data=cell.contacts(p,v)
    weights={k:cell.calibrate(x,y if k!="sham" else shuffled) for k,x in data.items()}
    return weights,dict(used=len(y),helpful=int((y>0).sum()),harmful=int((y<0).sum()),
      uninformative=int((y==0).sum()))


def digest(x):
    return sha256(x.contiguous().numpy().tobytes()).hexdigest()


def pack(matrix):
    assert matrix.shape==(256,5) and matrix.dtype==torch.bool
    return np.packbits(matrix.numpy().reshape(-1)).tobytes().hex()


def unpack(stream):
    assert len(stream)==320
    return np.unpackbits(np.frombuffer(bytes.fromhex(stream),np.uint8)).reshape(256,5).astype(bool)


def exam(net,trials,weights):
    assert len(trials)==256
    result={}
    for cond in task.CONDITIONS:
        p,v=before(net,trials,cond)
        route=net.route(p)
        votes={m:cell.request(p,v,weights,m) for m in cell.MODES}
        if cond=="intact":
            first=p
            fixed=votes["blind"]
        if cond!="cold":
            assert torch.equal(first,p) and torch.equal(fixed,votes["blind"])
        assert not any(torch.any(x & (route!=2)) for x in votes.values())
        assert not votes["original"].any() and torch.equal(votes["always"],route==2)
        original,visible,follow=score_options(net,trials,p,v)
        masks=dict(correct=original,opened=visible,follows=follow,automatic=route==1,
                   deferred=route==0,**votes)
        result[cond]=dict(mask={k:pack(t.view(-1,5)) for k,t in masks.items()},
             decision=digest(p),values=digest(v))
    return result


def analyse(item):
    data={k:unpack(v) for k,v in item["mask"].items()}
    yes=data["correct"]
    see=data["opened"]
    eligible=data["always"]
    assert np.all(eligible==~(data["automatic"]|data["deferred"]))
    assert not np.any(data["automatic"]&data["deferred"])
    slots=np.arange(5)[None,:]
    first_two=slots<2
    current=(slots==1)
    changes=np.arange(256)[:,None]%2==1
    useful=~yes&see&eligible
    solved=yes&eligible
    out=[]
    for name in cell.MODES:
        extra=data[name]
        assert not np.any(extra&~eligible)
        end=np.where(extra,see,yes)
        gains=extra&useful
        harmed=extra&yes&~see
        def count(y):
            return int((first_two&y).sum())
        complete=end.all(1)
        row=dict(method=name,n=512,ready=count(eligible),direct=count(yes),
            useful=count(useful),kept=count(solved),looks=count(extra),repaired=count(gains),
            followed=count(gains&data["follows"]),spoiled=count(harmed),needless=count(extra&solved),
            initial=int(extra[:,0].sum()),current=int(extra[:,1].sum()),
            correction=int((extra&changes&current).sum()),discussion=int((extra&~changes&current).sum()),
            correct=count(end),total=int(end.sum()),originals=int(end[:,0].sum()),
            now=int(end[:,1].sum()),proposed=int(end[:,2].sum()),displayed=int(end[:,3].sum()),
            outside=int(end[:,4].sum()),lost_display=int((yes[:,3]&~end[:,3]).sum()),
            lost_other=int((yes[:,4]&~end[:,4]).sum()),diverted=int(extra[:,3:].sum()),
            histories=int(complete.sum()),pairs=int((complete[::2]&complete[1::2]).sum()),
            stable=int((end[::2,1]&end[1::2,1]).sum()),voluntary_all=int(extra.sum()),
            net=count(end)-count(yes))
        assert row["net"]==row["repaired"]-row["spoiled"]
        out.append(row)
    return out


def decide(roll):
    reports=[]
    for group in task.PANELS:
        table={(r["condition"],r["method"]):r for r in roll if r["panel"]==group}
        def unchanged(mode):
            return all(table[c,mode]["diverted"]==0 and table[c,mode]["displayed"]==table[c,"original"]["displayed"] and
                       table[c,mode]["outside"]==table[c,"original"]["outside"] for c in task.CONDITIONS)
        for mode in cell.MODES:
            a=table["missing",mode]
            b=table["intact",mode]
            blind=a["correct"]-table["missing","blind"]["correct"]
            random=a["correct"]-table["missing","sham"]["correct"]
            enough=a["useful"]>=32 and a["repaired"]*4>=3*a["useful"]
            select=all(z["kept"]>0 and z["needless"]*10<=z["kept"] and z["spoiled"]<=4
                      and z["correction"]<=5 for z in (a,b))
            traced=a["repaired"]>0 and 4*a["followed"]>=3*a["repaired"]
            ok=enough and select and a["net"]>=40 and min(blind,random)>=24 and traced and unchanged(mode)
            reports.append(dict(panel=group,method=mode,coverage=int(enough),selective=int(select),
               exchange=int(traced),gain=a["net"],blind=blind,shuffled=random,other_same=int(unchanged(mode)),
               passed=int(ok)))
    return reports


def census(data):
    rows=[dict(panel=k,condition=c,**row) for k in task.PANELS for c in task.CONDITIONS
                 for row in analyse(data[k][c])]
    return dict(summary=rows,decisions=decide(rows))
