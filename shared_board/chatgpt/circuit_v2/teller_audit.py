"""Public check of the secondary TELLER first-piece and interaction counts."""
from pathlib import Path
import csv


def get(name):
    keys=("arm","side","n","k","role","mode")
    result={}
    for f in sorted((Path(__file__).resolve().parent/"metrics").glob(f"teller_{name}_*.csv")):
        with f.open(encoding="ascii",newline="") as stream:
            for x in csv.DictReader(stream):
                assert x["seed"]=="1" and x["exam"]==x["repeat"]
                key=tuple(x[k]for k in keys)
                assert key not in result
                result[key]=x
    return result


def audit():
    data=get("items")
    assert len(data)==800
    counts={}
    pairs=("pupil","reading")
    for arm in pairs:
        totals=[]
        for side in ("original","adapted"):
            q={(n,mode):item for (a,b,n,k,t,mode),item in data.items()
               if (a,b,t)==(arm,side,"route")}
            assert len(q)==60
            roster=sorted(set(n for n,m in q),key=int)
            assert len(roster)==12
            for n in roster:
                z=q[n,"native"]
                assert int(z["margin"])>1
                for l,r in (("native","same"),("native","advance"),("relay","both")):
                    for key in ("sequence","attempt","initial","proposal","branch","allocation"):
                        assert q[n,l][key]==q[n,r][key]
                for m in ("relay","advance","both"):
                    assert all(q[n,m][k]==z[k]for k in ("before","unmixed","site","gaps","quality","request"))
            stat=[]
            for mode in ("native","both"):
                changes=[q[n,mode] for n in roster]
                wrong=[t for t in changes if t["exact"]=="0"]
                assert all(t["stop"]=="1"and t["expected"]=="4"for t in wrong)
                first=sum(t["prefix"]=="0"for t in wrong)
                early=sum(t["early"]=="1"for t in wrong)
                print(arm,side,mode,"exact",12-len(wrong),"wrong at first",first,
                      "premature stops",early,"first branch 7",sum(t["branch"]=="7"for t in changes))
                stat.append({int(x["n"])for x in wrong})
            counts[arm,side]=stat
            totals.append(stat)
        # Sort the two histories by which copy supplied the lexical relay.
        errors=[totals[0][0],totals[0][1],totals[1][1],totals[1][0]]
        interaction=len(errors[0])-len(errors[1])-len(errors[2])+len(errors[3])
        print(arm,"errors, original then adapted recipient",list(map(len,errors)),
              "interaction on error counts",interaction)
    a,b=counts["pupil","original"]
    c,d=counts["pupil","adapted"]
    assert not a and not d and len(b)==3 and b<c and len(c)==7
    assert list(map(len,counts["reading","original"]))==[0,1]
    assert not any(counts["reading","adapted"])


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Leave assertions on")
    audit()
