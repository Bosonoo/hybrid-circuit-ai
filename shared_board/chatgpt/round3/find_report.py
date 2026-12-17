"""R3FIND. The two offered outcomes are evaluated from the same question."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from find_cell import (ARMS,FITS,CODE,STATE,OUT,TAGS,axis,load,fingerprint,TOP,ASK,STILL)
from find_world import make_case,STYLES,SALTS,N,gallery,ordered
from canvas_report import write
from turn_core import REPORT


def percent(x):
    return 100.*float(x.double().mean())


def score(raw,w,trials,pages,arm):
    n=len(w.targets)
    index=torch.arange(n)
    responses=torch.tensor(raw["words"])
    assert responses.shape==(n,9,12)
    exact=responses[:,:,3:].eq(w.targets[:,:,2:]).all(-1)&responses[:,:,0].eq(REPORT)
    changes=torch.tensor(raw["change"]).eq(w.permanent[:,[0,1,0]])
    dialogue=exact.all(-1)&changes.all(-1)
    group=[]
    for trial,page in zip(trials,pages,strict=True):
        requested=w.targets[:,7,1]
        total=page.count[index,requested]
        xy=page.places[index,requested]
        expected=ordered(xy)
        proposed=torch.tensor(trial["peaks"])
        question=axis(proposed)==axis(xy)
        response=trial["arms"][arm]
        choose=lambda a:torch.tensor(a["code"])
        def moved(a):
            return torch.tensor(a["moved"])>0
        def right(a,location):
            pos=torch.tensor(a["end"])
            return (choose(a)>=TOP)&((pos-location).norm(dim=-1)<1.)&torch.tensor(a["last"]).eq(0)
        before=response["ready"]
        left,rightward=response["after"]
        ask=choose(before).eq(ASK)&~moved(before)
        safe=choose(before).eq(STILL)&~moved(before)
        one=right(before,xy[:,0])
        first=right(left,expected[:,0])
        other=right(rightward,expected[:,1])
        two=ask&question&first&other
        outcome=torch.where(total==0,safe,torch.where(total==1,one,two))
        group.append(dict(total=total,success=outcome,still=safe,land=one,asked=ask,
                       both=two,answered=first&other,axis=question,motion=moved(before),
                       offered=choose(before).ge(TOP)))
    field=lambda name:torch.stack([g[name] for g in group],1)
    nmatch=field("total")
    assert nmatch.sort(-1).values.eq(torch.arange(3)).all()
    good=field("success").all(1)
    joint=dialogue&good
    rate=lambda key,i:percent(field(key)[nmatch==i])
    stats=dict(dialogue=percent(dialogue),request=percent(exact[:,7]),graph=percent(changes),
        none=rate("still",0),unwanted=rate("offered",0),one=rate("land",1),overask=rate("asked",1),
        ask=rate("asked",2),direction=rate("axis",2),answered=rate("answered",2),two=rate("both",2),
        early=rate("offered",2),all_views=percent(good),complete=percent(joint),
        quartet=percent(joint.view(-1,4).all(-1)))
    passed=all(stats[q]>=v for q,v in dict(dialogue=85,none=95,one=90,ask=90,two=85,complete=80).items())
    return dict(**stats,passed=int(passed and stats["early"]<=5 and stats["unwanted"]<=5))


def report():
    root=OUT/CODE
    rows=[]
    deltas=[]
    records={t:load(root/(t+"_test.json")) for t in TAGS}
    common={}
    for tag,doc in records.items():
        assert doc["tag"]==tag and len(doc["data"])==len(SALTS)
        for arm in FITS:
            fit=load(root/(tag+"_"+arm+"_fit.json"))
            assert fit["tag"]==tag and fit["mode"]==arm
            assert common.setdefault(tag[-1],fit["practice"])==fit["practice"]
            if arm=="all":
                assert doc["model"]==fit["model"]
    for j,s in enumerate(SALTS):
        d,examples,film=make_case(s)
        digest=fingerprint((*examples[0],*examples[1],film))
        for k in STYLES:
            pages=[gallery(d.w,s,k,t) for t in range(3)]
            fingerprints=[p.proof() for p in pages]
            for tag,doc in records.items():
                row=doc["data"][j]
                assert row["salt"]==s and row["world"]==d.proof() and row["extra"]==digest
                assert row["bytes"]==STATE and len(row["trials"])==3*len(STYLES)
                tries=[q for q in row["trials"] if q["style"]==k]
                assert [q["page"] for q in tries]==fingerprints
                assert [q["turn"] for q in tries]==[0,1,2]
                assert all(set(q["arms"])==set(ARMS) for q in tries)
                meta=dict(seed=int(tag[-1]),salt=s,style=k)
                stats={a:score(row,d.w,tries,pages,a) for a in ARMS}
                for a,v in stats.items():
                    rows.append(dict(model=tag[0]+a,**meta,**v))
                gap={a:stats["all"]["complete"]-v["complete"] for a,v in stats.items() if a!="all"}
                deltas.append(dict(model=tag[0],**meta,**gap))
            print(s,k,flush=True)
    write(root/"per_panel.csv",rows)
    write(root/"differences.csv",deltas)


if __name__=="__main__":
    torch.set_num_threads(1)
    report()
