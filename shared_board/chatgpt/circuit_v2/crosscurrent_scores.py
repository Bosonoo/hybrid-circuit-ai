"""Frozen two-source comparison with no fitted decoder and no sign selection."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import selfread_scores as s
from crosscurrent_run import folder,settings,LOCK,create,sig,BRANCH
from certainty_scores import bounds

FLOOR=1e-6
MAIN="oppose"
BASE=("incoming","delta","low_energy","uncertain")
ALL=(MAIN,"held_opposition",*BASE,"dip","low_at_notice")


def win(x,y):
    return 1. if x>y+FLOOR else 0. if x<y-FLOOR else .5


def flag(r,stage,slot,who):
    old,new=who
    a=r["answer"]
    assert a["exact"]==int(a["answer"]==sig(old) and a["stop"])
    assert a["new"]==int(a["answer"]==sig(new) and a["stop"])
    # The meaning of 'correct' is undefined on the unresolved conflict.
    lo,hi=bounds(a)
    right=-1 if stage=="ambiguous" else a["new"] if stage=="revision" else a["exact"]
    return dict(old=a["exact"],new=a["new"],wanted=right,low=lo,high=hi,
          strong=int(lo>=.95),stop=a["stop"],pieces=a["pieces"],least=a["least"],
          mean=a["mean"],entropy=a["entropy"],answer=a["answer"])


def describe(t,tag,history,r):
    focus=(r["origin"],r["new"])
    out={}
    for stage,rows in history.items():
        grades={}
        for slot,result in rows.items():
            who=dict(**tag,scenario=stage,stage=slot)
            record=flag(result,stage,slot,focus)
            grades[slot]=record
            scores={k:v for k,v in result.items() if k not in ("prob","answer","contacts")}
            p=result["prob"]
            assert len(p)==4 and abs(sum(p)-1.)<1e-5
            assert len(result["contacts"])==result["symbols"]
            assert 0<=result["oppose"]<=1+1e-8 and 0<=result["held_opposition"]<=1+1e-8
            t["stages"].append(dict(**who,**scores,**record,
                **dict(zip(("menu_write","menu_chat","menu_wait","menu_files"),p,strict=True))))
            for z in result["contacts"]:
                assert abs(z["signed"]-z["positive"]+z["negative"])<2e-5
            # One compact sequence per native scan. Store no spelling or token ID.
            trace=result["contacts"]
            assert all(z["step"]==j for j,z in enumerate(trace))
            t["contacts"].append(dict(**who,n=len(trace),
                **{k:" ".join(str(round(z[k]*1e5)) for z in trace)
                   for k in ("lexical","response","signed","positive","negative",
                             "prior","clash","jump","change","input_response")}))
        question=rows["question"]
        drive=rows.get("notice")
        actual=grades["question"]
        paper=grades.get("paper",{})
        fake=grades["alternate"]
        chosen=question["proposal"]
        before=drive["proposal"] if drive else -1
        aid=paper.get("wanted",-1)
        weaker=actual["wanted"]
        meaningful=int(tag["eligible"] and stage!="ambiguous")
        repair=int(meaningful and weaker==0 and aid==1)
        spoil=int(meaningful and weaker==1 and aid==0)
        value={k:drive[k] if drive else 0. for k in ("oppose","held_opposition","incoming","delta","dip")}
        value.update(low_at_notice=-drive["energy"] if drive else 0.,low_energy=-question["energy"],
                     uncertain=1.-actual["least"])
        row=dict(**tag,scenario=stage,**value,legitimate=meaningful,
             proposal=chosen,first=before,early=int(before not in (-1,2)),
             ask_wait=int(chosen==2),attempt=int(chosen==0),file=int(chosen==3),chat=int(chosen==1),
             direct=weaker,paper=aid,alternative=fake["wanted"],
             source=actual["old"],fresh=actual["new"],confident=actual["strong"],
             bad_confident=int(meaningful and not weaker and actual["strong"]),echo=fake["new"],
             page_old=paper.get("old",-1),repair=repair,spoil=spoil,used=repair*int(chosen==3),
             hurt=spoil*int(chosen==3),swap=int(meaningful and paper.get("old")==fake["new"]==1),
             backed=int(meaningful and weaker==1 and chosen==1))
        t["cases"].append(row)
        out[stage]=row
    return out


def pairing(t,tag,out):
    real,other,repeat=(out[x] for x in ("revision","side","confirm"))
    matched=0
    reverse=0
    if other["repair"] and real["spoil"]:
        more,less=other,real
        matched=1
    elif real["repair"] and other["spoil"]:
        more,less=real,other
        matched=1
        reverse=1
    ranking={k:win(more[k],less[k]) if matched else -1 for k in ALL}
    twice=int(matched and more["file"] and less["chat"])
    accurate=twice*int(not (more["early"] or less["early"])) if matched else 0
    confirm=win(real["oppose"],repeat["oppose"])
    row=dict(**tag,ready=matched,reverse=reverse,confirm=confirm,**ranking,proposals=twice,
          quiet_first=accurate,tie=int(matched and ranking[MAIN]==.5))
    t["pairs"].append(row)
    return row


def panel(t,meta,pairs):
    measures=[r for r in pairs if r["ready"]]
    valid=[r for r in pairs if r["eligible"]]
    meanwin={k:mean(r[k] for r in measures) if measures else -1 for k in ALL}
    lead=meanwin[MAIN]-max(meanwin[k] for k in BASE)
    row=dict(**meta,attempted=len(pairs),eligible=len(valid),n=len(measures),**meanwin,
       repeated=mean(r["confirm"] for r in valid) if valid else -1,
       gain=lead,ties=sum(r["tie"] for r in measures),reverse=sum(r["reverse"] for r in measures),
       both=sum(r["proposals"] for r in measures),quiet=sum(r["quiet_first"] for r in measures))
    t["panels"].append(row)
    return row


def evaluate(t,meta,test,exam,d):
    source=s.parent(s.ROOT,meta["arm"],meta["seed"])/s.VARIANT/"desk"
    path=folder(s.ROOT,meta["arm"],meta["seed"])
    if not (path/"settings.json").exists():
        return
    cfg=settings(s.fetch(source/"settings.json"),d)
    assert s.fetch(path/"settings.json")==cfg
    joined=[]
    summaries=[]
    proof={}
    for k in s.EXAMS:
        rows=[]
        for j,item in enumerate(test[k]):
            key=k+str(j)
            p=path/(key+".json")
            if not p.exists():
                continue
            x=s.fetch(p)
            code,eligible,saved=s.start_result(source/k,exam[k][j])
            assert x["meta"]["setup"]==sig(cfg) and x["meta"]["receipt"]==code
            assert x["meta"]["item"]==sig(item) and x["meta"]["eligible"]==eligible
            proof[key]=s.digest(p)
            tag=dict(**meta,panel=k,j=j,eligible=eligible)
            t["files"].append(dict(**tag,source=code,case=proof[key],setting=sig(cfg),
                                  observed=saved,seconds=x["seconds"]))
            if not saved:
                assert not eligible and not x["branches"]
                continue
            if eligible:
                assert x["meta"]["paper"]==sig(item["origin"])
            assert set(x["branches"])==set(BRANCH)
            assert len({r["question"]["image"] for r in x["branches"].values()})==1
            latest=x["baseline"]
            t["baseline"].append(dict(**tag,**latest))
            out=describe(t,tag,x["branches"],item)
            rows.append(pairing(t,tag,out))
        joined.extend(rows)
        if rows:
            summaries.append(panel(t,dict(**meta,panel=k),rows))
    if not (path/"result.json").is_file():
        return
    assert len(proof)==2*s.SIZE and s.fetch(path/"result.json")==dict(setup=sig(cfg),proofs=proof)
    merged=panel(t,dict(**meta,panel="both"),joined)
    stable=int(len(summaries)==2 and all(a["n"]>=6 and a[MAIN]>=.70 for a in summaries))
    decision=int(stable and merged["n"]>=12 and merged[MAIN]>=.75 and merged["gain"]>=.1-1e-12
                  and merged["repeated"]>=.75)
    t["decisions"].append(dict(**merged,stable=stable,passed=decision,
               prediction=int(merged["n"]>0 and merged[MAIN]<.75 and merged["repeated"]>=.75 and not decision)))


def emit():
    t=defaultdict(list)
    exam,seal=s.cases()
    test,d=create(exam)
    assert d==LOCK
    for a in s.MODELS:
        for i in (1,2,3):
            evaluate(t,dict(arm=a,seed=i),test,exam,seal)
    print("CROSSCURRENT",len(t["decisions"]),len(t["cases"]),len(t["pairs"]))
    for k,rows in t.items():
        step=250 if k=="contacts" else 860
        for n in range(0,len(rows),step):
            report.output("crosscurrent_"+k+"_%02d.csv"%(1+n//step),rows[n:n+step])


if __name__=="__main__":
    emit()
