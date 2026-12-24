"""Reconstruct REFERRAL and check the comparisons by direct row selection."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import referral as f


def test():
    t=f.run()
    assert list(map(lambda x:len(t[x]),("trials","moves","decision")))==[480,1440,108]
    for r in t["moves"]:
        xs=[x for x in t["trials"]if all(x[k]==r[k]for k in ("arm","seed","delay","task"))]
        assert len(xs)==8
        spend=[x["use_"+r["rule"]]for x in xs]
        if r["rule"]!="threshold":assert sum(spend)==4
        picked={int((i+r["shift"])%8)for i,a in enumerate(spend)if a}
        assert sum(x["after"if i in picked else"before"]for i,x in enumerate(xs))==r["after"]
        assert sum(xs[i]["charge"]for i in picked)==r["charge"]
    linked=[r for r in t["decision"]if r["arm"]=="linked"and r["delay"]and r["role"]=="names"and r["rule"]=="confidence"]
    assert len(linked)==3 and sum(r["before"]for r in linked)==29 and sum(r["all"]for r in linked)==34
    print("REFERRAL",len(t["trials"]),"opportunities",len(t["moves"]),"rotations",sum(r["passed"]for r in linked),"primary fits")


if __name__=="__main__":test()
