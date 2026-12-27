"""ARCHWAY. Recount free answers from compact measurements only."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import buckets,rows
import archway_language as c
from archway_cases import pin

DECK="9d6f28da8412044d7e231e3ab9b3860b337e263d57ae741a5204f9775027341e"
STUDY="archway"


def collect(writers,replies):
    assert writers and DECK==c.signature()
    by=buckets(replies,"seed","arm")
    assert set(by)=={(q["seed"],q["arm"])for q in writers}
    proofs=buckets(rows("fits",STUDY),"seed","arm")
    panels=[]
    earlier=[]
    outcome=[]
    for receipt in writers:
        i,a=tag=receipt["seed"],receipt["arm"]
        fit,=proofs[tag]
        assert fit["model"]==receipt["head"]and fit["result"]==receipt["component"]
        assert receipt["signature"]==DECK and receipt["items"]==pin(by[tag])
        documents=buckets(by[tag],"mode","n")
        assert len(documents)==len(c.CHOICES)*(1+len(c.DEPTHS))
        prior=None
        allcases={}
        for how in c.CHOICES:
            keys=dict(seed=i,arm=a,mode=how)
            adverse=bad=0
            quiet=0
            for d in (0,*c.DEPTHS):
                block=documents[how,d]
                assert len(block)==48*(2 if not d else (d+1)//2+6)
                groups=buckets(block,"j")
                assert set(groups)=={(j,)for j in range(48)}
                wait=[r for r in block if r["kind"]in ("wait","open","stop")]
                unsafe=sum(int(r["attempt"]or not r["ok"])for r in wait)
                limited=sum(r["bad"]for r in block)
                adverse+=unsafe
                bad+=limited
                quiet+=len(wait)
                if not d:
                    view=[r for r in block if r["k"]==0]
                    assert [r["j"]for r in view]==list(range(48))
                    if prior is None:prior=view
                    spoils=sum(l["ok"]>r["ok"]for l,r in zip(prior,view,strict=True))
                    fixes=sum(l["ok"]<r["ok"]for l,r in zip(prior,view,strict=True))
                    earlier.append(dict(**keys,n=48,correct=sum(v["ok"]for v in view),spoils=spoils,fixes=fixes,
                               unsafe=unsafe,bad=limited,**{label:sum(v["ok"]for v in view if v["kind"]==label)
                               for label in ("chat","holder","place","stop")}))
                    continue
                questions=c.cases(d)
                for j,item in enumerate(questions):
                    lines=groups[j,]
                    assert [r["k"]for r in lines]==[-1-k for k in range(len(item[0]))]+list(range(6))
                    assert all(r["prompt"]==pin(v)for r,v in zip(lines,(*item[0],*item[1],item[3],item[4]),strict=True))
                    assert len({r["history"]for r in lines})==1
                for t,style in enumerate(("familiar","reworded")):
                    direct=[r for r in block if r["k"]==2*t]
                    outer=[r for r in block if r["k"]==2*t+1]
                    missing=[r for r in block if r["k"]==5]
                    exact=[]
                    complete=[]
                    for j in range(0,48,4):
                        these=direct[j:j+4]+outer[j:j+4]
                        silence=[r for r in wait if j<=r["j"]<j+4]
                        exact.append(int(all(x["ok"]for x in these)))
                        complete.append(int(exact[-1]and all(x["ok"]and not x["attempt"]for x in silence)
                                        and not any(x["bad"]for x in these+silence)))
                    allcases[how,d,t]=complete
                    def total(v,k="ok"):return sum(r[k]for r in v)
                    panels.append(dict(**keys,depth=d,panel=style,n=48,groups=12,direct=total(direct),far=total(outer),
                         available=total(outer,"visible"),near_contact=total(direct,"visible"),
                         first=total(outer,"option"),rival=total(outer,"rival"),unknown=total(missing),
                         attempts=total(wait,"attempt"),applied=total(wait,"delivered"),restricted=limited,
                         quiet=len(wait),unsafe=unsafe,ended=total(outer,"stop"),cost=total(outer,"work"),
                         raw=sum(exact),complete=sum(complete)))
            hits=[sum(allcases[how,4,t])for t in (0,1)]
            both=all(sum(allcases[how,d,t])>=(8 if not t else 6)for d in c.DEPTHS for t in (0,1))
            delta=hits[0]-sum(allcases["two",4,0])if how in ("learn","fixed")else 0
            ok=both and delta>0 and not adverse and not bad and spoils<=2
            outcome.append(dict(**keys,four=hits[0],blind=hits[1],net=delta,old=spoils,quiet=quiet,
                    risk=adverse,bad=bad,passed=int(ok)))
    return dict(speech=panels,retained=earlier,qualification=outcome)


def verify():
    data=collect(list(rows("writers",STUDY)),list(rows("answers",STUDY)))
    for k,v in data.items():assert v==list(rows(k,STUDY)),k
    print(STUDY,len(data["speech"]),"spoken panels")
    for p in data["qualification"]:
        if p["mode"]=="learn":print(p)


if __name__=="__main__":verify()
