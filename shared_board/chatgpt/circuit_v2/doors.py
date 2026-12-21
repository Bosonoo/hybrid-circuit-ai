"""DOORS. Recount INVITE without model access, raw answers, fitting or simulator intervention."""
from pathlib import Path
from collections import defaultdict,Counter
import argparse
import csv
import io
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from reread import ROOT,MODELS,read

LEVEL=.65
TOL=1.e-5
FLOOR=1.e-30
KEY=("arm","seed","variant")
VIEWS=("parent","active","reassigned")


def check(r):
    def probabilities(prefix):
        v=tuple(float(r[prefix+str(i)]) for i in range(4))
        assert all(0<=u<=1+TOL for u in v) and abs(sum(v)-1)<TOL
        return v
    old=probabilities("old")
    now=probabilities("now")
    assert old[0]==now[0] and abs(now[1]*old[3]-old[1]*now[3])<TOL
    assert int(r["first"])==(now.index(max(now)) if max(now)>=LEVEL else 2)
    return old


def limit(levels,direct,offered):
    """Optimistic projected response. Exact if its spelling and stop in the earlier probe were right."""
    w,c,q,f=levels
    amount=c+f
    mass=amount+q
    fixed=amount<FLOOR
    if fixed:
        answer,file=c,f
    else:
        answer,file=mass*(c/amount),mass*(f/amount)
    best=max(answer*direct,file*offered)
    any_source=mass*max(direct,offered)
    return dict(no_support=int(fixed),thin=int(abs(best-LEVEL)<=TOL or abs(any_source-LEVEL)<=TOL),
                kept=int(best+TOL>=LEVEL),free=int(any_source+TOL>=LEVEL),
                chat_possible=int(answer+TOL>=LEVEL),file_possible=int(file+TOL>=LEVEL),
                activate=int(max(answer,file)+TOL>=LEVEL))


def per_pair(r,yes,no):
    if yes is not None:
        old=check(yes)
        first=int(yes["first"])
        assert (first==1)==bool(int(r["chat"]))
        assert (first==3)==bool(int(r["file"]))
    assert bool(int(r["present"]))==(yes is not None)
    if no is not None:
        denial=check(no)
        assert int(r["negative"])==int(int(no["first"])!=2)
        quiet=int(denial[0]<LEVEL+TOL)
        close=int(abs(denial[0]-LEVEL)<=TOL)
    else:
        quiet=close=0
        assert int(r["declined"])==0
    direct,offered=(int(r[k]) for k in ("direct","offer"))
    actual,matched,eligible=(int(r[k]) for k in ("exact","matched","eligible"))
    if not eligible:
        assert not direct and not offered
    assert actual==int(r["chat"])*direct+int(r["file"])*offered
    assert matched==actual*int(r["declined"])
    bounds=limit(old,direct,offered) if yes is not None else limit((1.,0.,0.,0.),0,0)
    bound=bounds["kept"]
    free=bounds["free"]
    kept_pair=bound*quiet
    free_pair=free*quiet
    assert 0<=actual<=bound<=free<=int(bool(direct or offered))<=eligible<=1
    assert 0<=matched<=kept_pair<=free_pair<=1
    if eligible:
        assert int(r["reply"])<=bounds["activate"]
    return dict(**bounds,n=1,present=int(yes is not None),eligible=eligible,actual=actual,
        exact_pair=matched,kept_pair=kept_pair,free_pair=free_pair,
        near=max(bounds["thin"],close),denied=int(r["negative"]),quiet_possible=quiet,
        pressure_gain=bound-actual,split_loss=free-bound,other=1-free,
        pressure_pair=kept_pair-matched,split_pair=free_pair-kept_pair,other_pair=1-free_pair,
        neither=eligible*(1-max(direct,offered)),direct=direct,offer=offered,
        keep_file=int(bounds["file_possible"] and offered),lost_read=int(offered and not direct and not bound),
        physical=int(r["scheduled"]),done=int(r["complete"]),press=int(r["press"]))


def group(rows):
    summary=Counter()
    for r in rows:
        summary.update(r)
    assert summary["other"]+summary["split_loss"]+summary["pressure_gain"]+summary["actual"]==summary["n"]
    assert summary["other_pair"]+summary["split_pair"]+summary["pressure_pair"]+summary["exact_pair"]==summary["n"]
    return dict(summary)


def recount(root=ROOT):
    choices={}
    for r in read(root,"invite_choices"):
        if not r["item"].startswith(("reply","hold")):
            continue
        key=tuple(r[k] for k in KEY)+(r["j"],r["item"])
        assert key not in choices
        choices[key]=r
    totals={}
    for r in read(root,"invite_totals"):
        key=tuple(r[k] for k in KEY)
        assert key not in totals
        totals[key]=r
    by=defaultdict(dict)
    for r in read(root,"invite_pairs"):
        key=tuple(r[k] for k in KEY)
        arm,i,variant=key
        assert arm in MODELS and i in ("1","2","3") and variant in VIEWS
        j,q=r["j"],r["q"]
        idx=(int(j),int(q))
        assert idx not in by[key] and 0<=idx[0]<24 and 0<=idx[1]<12
        yes,no=(choices.pop(key+(j,t+q),None) for t in ("reply","hold"))
        by[key][idx]=per_pair(r,yes,no)
    # The source scorer may export completed previews for an in-progress arm.
    # Every present choice must either be included above or belong to an unfinished account.
    assert all((int(k[3]),int(k[4].removeprefix("reply").removeprefix("hold"))) not in by[k[:3]]
               for k in choices)
    panels=[]
    forms=[]
    for key,samples in sorted(by.items()):
        if key not in totals:
            assert len(samples)<288
            continue
        assert len(samples)==288
        summary=group(samples.values())
        for k,label in (("eligible","eligible"),("actual","exact"),("exact_pair","matched"),
                        ("denied","negative"),("physical","scheduled"),("done","complete"),
                        ("direct","direct"),("offer","offer"),("press","press")):
            assert summary[k]==int(totals[key][label])
        assert summary["physical"]==48
        p=dict(zip(KEY,key))
        panels.append(dict(**p,**summary,too_low=int(summary["kept"]<231),
                     most_else=int(2*(288-summary["kept"])>288-summary["actual"])))
        for q in range(12):
            block=group(samples[j,q] for j in range(24))
            assert block["n"]==24 and block["physical"]==4
            forms.append(dict(**p,q=q,**block))
    assert len(panels)==len(totals)>0
    return {"doors_totals":panels,"doors_forms":forms}


def encode(rows):
    s=io.StringIO(newline="")
    w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return s.getvalue().encode()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build",action="store_true")
    args=p.parse_args()
    for stem,rows in recount().items():
        dst=ROOT/"metrics"/(stem+".csv")
        raw=encode(rows)
        if args.build:
            dst.write_bytes(raw)
        if dst.read_bytes().replace(b"\r\n",b"\n")!=raw:
            raise ValueError(stem+" recount mismatch")
        print(stem,len(rows),"rows")


if __name__=="__main__":
    main()
