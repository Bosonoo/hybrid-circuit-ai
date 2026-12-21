"""POLARITY. Supervise action permissions, never score a free answer here."""
from polarity_cases import VERSIONS,TASKS


def measure(currents,quiz,verbs,k,serial,nkeys,maximum):
    counts=[]
    pairs=[]
    for mode,(task,examples) in quiz.items():
        both=yes=no=ties=0
        for j,(x,y) in enumerate(examples):
            a,b=currents[x],currents[y]
            if k=="sorted" and mode not in ("source","edits"):
                assert a==b
            plus=int(a[task]>0.)
            minus=int(b[task]<=0.)
            yes+=plus
            no+=minus
            both+=plus*minus
            ties+=int(a[task]==b[task])
            pairs.append(dict(panel=mode,j=j,use=plus,avoid=minus,both=plus*minus,
                 asked=TASKS[task],positive=a[task],negative=b[task],
                 extra_positive=a[1-task],extra_negative=b[1-task]))
        counts.append(dict(panel=mode,n=len(examples),both=both,use=yes,avoid=no,equal=ties))
    marks=[]
    old=[]
    for action in ("Name","Give","List"):
        for group in ("object","person","page"):
            scores=[]
            for v,j,w,t in verbs:
                if group!=v or w!=action:
                    continue
                a,b=currents[t]
                ok=int((a>0)==(group=="page"))
                old.append(dict(verb=w,topic=v,j=j,ask=a,change=b,right=ok))
                if j:
                    scores.append(ok)
            assert len(scores)==3
            marks.append(dict(verb=action,topic=group,right=sum(scores),n=len(scores)))
    meta=[dict(serial=serial,total=nkeys,longest=maximum,signals=len(currents))]
    return dict(panels=counts,pairs=pairs,phrases=old,verbs=marks,calibration=meta)


def summary(results):
    tabs={k:{r["panel"]:r for r in results[k]["panels"]} for k in VERSIONS}
    keys=("paper_first","paper_last","update_first","update_last")
    scores=[]
    for k in VERSIONS:
        d=tabs[k]
        a,b=d["source"],d["edits"]
        old=int(a["both"]>=112 and min(a["use"],a["avoid"])>=120 and
                min(b["both"],b["use"],b["avoid"])>=192)
        equal=int(d["source_equal"]["both"]>=14 and d["edits_equal"]["both"]>=56)
        low=min(r["right"] for r in results[k]["verbs"])
        weakest=min(d[q]["both"]/d[q]["n"] for q in keys)
        gap=min((d[q]["both"]-tabs[v][q]["both"])/d[q]["n"] for q in keys for v in ("sorted","shuffled"))
        scores.append(dict(version=k,old=old,order=equal,minimum=weakest,lead=gap,verb=low,
            passed=int(old and equal and low==3 and weakest>=.8 and gap>=.2)))
    return scores
