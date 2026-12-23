"""Arithmetic and lexical edge checks for the public VERBCLOCK tables."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_stagecraft_public import index


def check_examples():
    from verbclock import occurrences,c
    for name,_,a,b,*unused in c.DEVICES:
        for phrase in (a,b):
            now,then,good,n=next(occurrences(phrase,name))
            assert good==1 and then==0 and now>0 and n>=2
    assert list(occurrences("A bellflower.","bell"))==[]
    assert next(occurrences("We rang the lantern.","lantern"))[2]==0
    assert next(occurrences("They carried a lantern.","lantern"))[2]==-1


def audit():
    dims=("author","seed","arm","form")
    keys=(*dims,"j","change")
    trials=index("verbclock","stories",keys)
    summary=index("verbclock","counts",dims)
    compare=index("dramaturgy","stories",keys)
    assert summary and len(trials)==96*len(summary) and trials.keys()==compare.keys()
    cols=("known right other unknown mentioned any_stem exact observed late earlier facts "
          "checked broader use_any same_before compatibility_flip wrong_same").split()
    for k,row in summary.items():
        lines=[]
        for j in range(24):
            for d in range(4):
                key=(*k,str(j),str(d))
                a=trials[key]
                ref=compare[key]
                assert a["display"]==ref["content"]
                y={c:int(a[c])for c in cols}
                assert set(y.values())<={0,1}
                assert y["right"]+y["other"]==y["known"]==y["mentioned"]-y["unknown"]
                assert y["known"]>=y["exact"]>=y["observed"]
                assert y["observed"]==int(k[2]!="off")*y["exact"]
                assert y["compatibility_flip"]<=y["same_before"]<=y["exact"]
                assert y["wrong_same"]==y["same_before"]*y["other"]
                if k[2]!="learned":assert not y["same_before"]
                assert y["facts"]==int(ref["facts"])and y["checked"]==int(ref["checked"])
                assert y["broader"]==int(ref["consistent"])*y["any_stem"]
                assert y["use_any"]==y["facts"]*y["any_stem"]
                assert y["right"]<=y["any_stem"]<=y["mentioned"]
                if y["observed"]:
                    pre,peak,on=(int(a[s])for s in ("pre","peak","on"))
                    assert 0<=pre<=peak<=10000 and 0<=on<=10000
                    assert y["late"]==int(peak<5000<=on) and y["earlier"]==int(peak>=5000)
                else:assert y["late"]==y["earlier"]==0 and int(a["peak"])==-1
                lines.append(a)
        assert all(int(row[n])==sum(int(r[n]) for r in lines)for n in cols)
        for m,n in (("pre","mean_at_action"),("on","mean_at_item")):
            selected=[int(a[m])for a in lines if int(a["observed"])]
            if selected:assert abs(float(row[n])-sum(selected)/(10000*len(selected)))<1.e-8
            else:assert row[n]==""
    print("VERBCLOCK",len(summary),"panels",len(trials),"readings")


if __name__=="__main__":
    assert not sys.flags.optimize
    if "--public"in sys.argv:audit()
    else:check_examples()
