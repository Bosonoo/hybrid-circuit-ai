"""Recount the SHUTTLE frozen focus and interference audit with no local model."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import loom_counts as c

CONTROL=("spoken","normal","depth","address","old_depth","old_address","earlier","prior_earlier")
QUESTIONS=("holder","implied","other")
TYPES=dict(serial=96,write=48)


def totals(records):
    summary=[]
    for (i,task,k),group in sorted(c.buckets(records,"seed","task","kind").items()):
        assert k in (*QUESTIONS,"story")and(task=="write"or k!="story")
        assert [r["j"]for r in group]==list(range(TYPES[task]))
        for row in group:
            assert all(row[c]in (0,1)for c in CONTROL)
            if k=="holder":
                assert row["depth"]==row["old_depth"]and row["address"]==row["old_address"]
            assert row["mode"]in (0,1,2)and -10001<=row["cosine"]<=10001
        for name in CONTROL:
            if k!="story"and name in CONTROL[-2:]:continue
            # For story, compare changes to the two depths combined. For questions
            # compare against the original emitted exact answer including stop.
            old="depth"if k=="story"else "spoken"
            gain=sum(r[old]<r[name]for r in group)
            loss=sum(r[name]<r[old]for r in group)
            hits=sum(r[name]for r in group)
            assert sum(r[old]for r in group)+gain-loss==hits
            groups=sum(all(x[name]for x in group[j:j+4])for j in range(0,len(group),4))
            summary.append(dict(seed=i,task=task,kind=k,mode=name,n=len(group),exact=hits,
                   groups=groups,repairs=gain,spoils=loss,reference=old,
                   tell=sum(r["mode"]==0 for r in group),wait=sum(r["mode"]==1 for r in group),
                   retrieve=sum(r["mode"]==2 for r in group),cosine=round(sum(r["cosine"]for r in group)/len(group))))
    return summary


def change(records):
    out=[]
    for (i,),v in sorted(c.buckets([r for r in records if r["kind"]=="story"],"seed").items()):
        assert len(v)==48
        count=lambda key:sum(r[key]for r in v)
        out.append(dict(seed=i,n=48,delivered=count("spoken"),latent=count("depth"),
            earlier=count("earlier"),initial=count("old_address"),supplied=count("address"),
            donor_gain=count("earlier")-count("depth"),decay=count("old_address")-count("address"),
            repairs=sum(r["earlier"]>r["depth"]for r in v),spoils=sum(r["earlier"]<r["depth"]for r in v),
            idle=sum(r["empty"]for r in v),correct_focus=int(count("depth")>=40)))
    return out


def test():
    x=list(c.rows("items","shuttle"))
    assert x and list(c.rows("summary","shuttle"))==totals(x)
    decisions=change(x)
    assert decisions==list(c.rows("findings","shuttle"))
    assert len(x)==len(decisions)*480
    print("SHUTTLE",len(x),"retrievals",len(decisions),"starts")
    if len(decisions)==3:
        print("loss first",sum(r["decay"]>=10 for r in decisions)>=2,
             "focus",sum(r["donor_gain"]>=10 for r in decisions)>=2,
             "already present",all(r["correct_focus"]for r in decisions))


if __name__=="__main__":
    assert not sys.flags.optimize
    test()
