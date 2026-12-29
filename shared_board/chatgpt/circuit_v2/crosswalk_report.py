"""CROSSWALK. Retain per-turn state checks, commands, contributions and unassisted outcomes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from crosswalk_mask import collect,ARMS,pin,BITS,deck,exam,setup,rows
from crosswalk_marks import RATINGS
from crosswalk_cases import group
from pilothouse_report import ask,utterance
import crosswalk_counts as public
from report import output


def event(i,a,n,item,label,ranks,bits):
    data,digest,repeat,t,u=item
    x=deck(i)[n]
    form,prior,first=group(n)
    tag=dict(seed=i,arm=a,n=n,j=x["j"],form=form,scene=x["scene"])
    lines=[]
    for k,((role,text),z,obs,current)in enumerate(zip(x["turns"],data["history"],data["observed"],data["pulse"],strict=True)):
        detail=utterance(z)
        assert detail["request"]==pin(text)
        dest=x["endpoint"] if role=="route" else x["location"] if role=="place" else ""
        exact,short=ask(dest,z)
        w=data["checks"][0]["gap"] if role=="route" else []
        if obs is not None:assert 1<=obs["words"]<=52
        lines.append(dict(**tag,k=k,role=role,**detail,target=pin(dest),exact=exact,short=short,
                     internal=int(bool(w)and min(w)>1.e-6),margins=pin(w),width=len(w),
                     gap=round(min(w)*1.e6) if w else 0,flip=x["invert"],before_story=x["first"],
                     distance=x["depth"],command=pin(z["prob"]),lead=round((z["prob"][0]-z["prob"][1])*1.e6),
                     initial_raw=int(z["raw"][0]!=3),delivered=int(z["ids"][0]!=3),listener=pin(obs),
                     gain=current["gain"],has_gain=int(z["route"]>0),adjust=current["maximum"],
                     hits=current["hits"],changed=current["changes"],first_changed=current["first"],
                     profile=current["stamp"]))
    return dict(**tag,study=pin(x),logs=pin(lines),history=pin(data["history"]),check=pin(data["checks"]),
                active_first=first,prior=prior,signature=label,rank=ranks.get(label,0),
                exam=digest,repeat=repeat,ms=t,again=u,state=data["snapshot"],
                **dict(zip(BITS,map(int,bits),strict=True))),lines


def export(h,i):
    cfg,records,keys,known,ranks,digest=collect(h,i)
    answers=[]
    if ranks:
        ref,raw=RATINGS[i]
        answers=raw.split()
        assert digest==ref and len(answers)==len(ranks) and all(len(v)==5 and set(v)<={"0","1"}for v in answers)
    log=[]
    utterances=[]
    for a in ARMS:
        for n in range(60):
            key=keys[a,n]
            bits="00000"if key=="none"else answers[ranks[key]-1] if key in ranks else known[key]
            trial=event(i,a,n,records[a,n],key,ranks,bits)
            log.append(trial[0])
            utterances.extend(trial[1])
    run=dict(seed=i,config=pin(cfg),actor=cfg["actor"],package=cfg["package"],head=cfg["head"]["values"],
             projection=cfg["projection"],design=cfg["deck"],parameters=cfg["count"],charge=0,
             source=cfg["source"],scripts=pin(cfg["scripts"]),bridge=cfg["bridge"],
             new=len(answers),cards=digest,marks=pin(answers),records=pin(log),lines=pin(utterances))
    return dict(runs=[run],records=log,lines=utterances)


def report(h):
    data={k:[]for k in public.RAW}
    for i in (1,2,3):
        d=h/exam.ROOT/str(i)
        assert d.resolve()==d
        if (d/"cards.jsonl").is_file():
            for name,part in export(h,i).items():data[name].extend(part)
    assert data["runs"]
    data.update(public.total(**data))
    for k,v in data.items():
        for j in range(0,len(v),512):output(f"crosswalk_{k}_{j//512+1:03d}.csv",v[j:j+512])
        assert list(rows(k,"crosswalk"))==v,k
    public.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
