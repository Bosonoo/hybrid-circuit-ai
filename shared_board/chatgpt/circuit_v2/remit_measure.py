"""REMIT. Question-only measures, with actual free response scoring kept separate."""
from remit_cases import VERSIONS,forms


def evaluate(signal,section,old):
    rows=[]
    panels=[]
    for k,z in section.items():
        both=correct=idle=0
        for j,(yes,no) in enumerate(z):
            a,b=signal[yes],signal[no]
            assert k!="equal" or a==b
            plus=int(a>0.)
            minus=int(b<=0.)
            correct+=plus
            idle+=minus
            both+=plus*minus
            rows.append(dict(panel=k,j=j,yes=a,no=b,use=plus,refuse=minus,both=plus*minus))
        panels.append(dict(panel=k,n=len(z),use=correct,refuse=idle,both=both,always=len(z),
                        unnecessary=len(z),always_both=0))
    assert panels[0]["panel"]=="new" and panels[1]["both"]==0
    basic=[]
    verbs=[]
    for v in ("Name","Give","List"):
        for g in ("object","person","page"):
            keys=[(group,k,w,t) for group,k,w,t in old if group==g and w==v]
            assert len(keys)==4
            states=[]
            for _,k,_,s in keys:
                y=signal[s]
                active=int(y>0.)
                right=int(active==int(g=="page"))
                basic.append(dict(verb=v,group=g,form=k,vote=y,use=active,correct=right))
                if k:
                    states.append(right)
            verbs.append(dict(verb=v,group=g,forms=3,n=36,correct=sum(states)*12))
    return dict(probes=rows,sets=panels,basic=basic,verbs=verbs)


def summarize(table):
    def select(name):
        return next(x for x in table[name]["sets"] if x["panel"]=="new")
    control=select("reassigned")
    results=[]
    for name in VERSIONS:
        held=select(name)
        low=min(r["correct"] for r in table[name]["verbs"])
        gain=held["both"]-control["both"]
        minimum=min(held["use"],held["refuse"])
        passed=int(held["both"]>=112 and minimum>=120 and gain>=24)
        results.append(dict(version=name,n=held["n"],both=held["both"],positive=held["use"],
            negative=held["refuse"],net=gain,weakest=low,passed=passed,secondary=int(low>=33),
            together=int(passed and low>=33)))
    return results
