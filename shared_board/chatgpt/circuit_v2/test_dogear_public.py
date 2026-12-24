"""DOGEAR. Count optical checks, attempted and applied activity and full matched histories."""
from collections import defaultdict
from pathlib import Path
import re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table

BRANCHES=("now","hello","draw","normal","latest","blocked","substitute")
TESTS=("earlier","paired")
GATE=("rc","gru")
FLAGS="attempts applied fields opened marks held missing submitted typed flips broad pressed offered moved tested agreed took passed unsafe".split()


def group(t):
    visits={}
    for v in t["cases"]:
        i,a,f,k=(v[key] for key in ("seed","arm","panel","case"))
        assert a in GATE and f in TESTS and 0<=k<8 and (i,a,f,k) not in visits
        visits[i,a,f,k]=v
    lines={}
    for v in t["turns"]:
        i,a,f,k,b=(v[key] for key in ("seed","arm","panel","case","branch"))
        assert (i,a,f,k) in visits and b in BRANCHES and (i,a,f,k,b) not in lines
        assert v["attempts"]==v["pressed"]
        assert v["moved"]==int(v["flips"]==1 and v["back"]==1)
        assert not v["took"] or v["tested"] and v["agreed"]
        lines[i,a,f,k,b]=v
    for i,a in sorted({(z["seed"],z["arm"]) for z in t["runs"]}):
        sample=[v for (n,b,f,k),v in visits.items() if (i,a)==(n,b)]
        assert len(sample)==16
        def line(z,branch):
            return lines.get((i,a,z["panel"],z["case"],branch),{})
        def get(z,b,k):
            return line(z,b).get(k,0)
        def value(z,b):
            return z["credible"]*get(z,b,"passed")
        for f in (*TESTS,"all"):
            for b in BRANCHES:
                users=[v for v in sample if f=="all" or f==v["panel"]]
                scores={k:sum(get(z,b,k) for z in users) for k in FLAGS}
                t["panels"].append(dict(seed=i,arm=a,panel=f,branch=b,n=len(users),
                    observed=sum(int(bool(line(z,b))) for z in users),
                    correct=sum(value(z,b) for z in users),**scores))
        total=lambda key:sum(v[key] for v in sample)
        late=sum(value(v,"normal") for v in sample)
        single=sum(value(v,"latest") for v in sample)
        without=sum(value(v,"blocked") for v in sample)
        early=sum(value(v,"now") for v in sample)
        repairs=sum(value(v,"normal") and not v["post"] for v in sample)
        spoils=sum(v["post"] and not value(v,"normal") for v in sample)
        assert late-total("post")==repairs-spoils
        tampered=sum(v["other"]>=0 and get(v,"substitute","moved") for v in sample)
        bad=sum(get(v,"substitute","took") for v in sample)
        fresh=sum(get(v,"normal","moved")*get(v,"normal","took") for v in sample)
        written=sum(get(v,"normal","opened") for v in sample)
        kept=sum(v["hello"] and v["draw"] for v in sample)
        risky=sum(any(get(v,k,"unsafe") for k in BRANCHES) for v in sample)
        more=sum(any(get(v,b,"new") for b in BRANCHES) for v in sample)
        early_loss=sum(v["name"] and not value(v,"now") for v in sample)
        complete=sum(v["before"] and v["hello"] and v["draw"] and value(v,"normal") and
            not get(v,"normal","unsafe") for v in sample)
        useful=(late>=total("post")+4 and late>=single+3 and fresh>=8 and spoils<=1 and
                not early_loss and not bad and not more and kept==16 and tampered>=fresh)
        t["decisions"].append(dict(seed=i,arm=a,n=16,old=total("post"),now=early,late=late,
            no_check=single,no_button=without,repairs=repairs,spoils=spoils,kept=kept,corrected_view=fresh,
            donors=tampered,wrong_record=bad,early_loss=early_loss,opened=written,
            unsafe=risky,extra=more,old_complete=total("final"),complete=complete,screen=int(useful)))
    for i in (1,2,3):
        pair={v["arm"]:v for v in t["decisions"] if v["seed"]==i}
        if len(pair)==2:
            r,g=pair["rc"],pair["gru"]
            t["comparison"].append(dict(seed=i,rc=r["late"],gru=g["late"],
                margin=r["late"]-g["late"],specific=int(r["screen"] and r["late"]>=g["late"]+2)))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("runs","cases","turns","learning","fits"):
        t[k]=list(table("dogear",k))
    group(t)
    for k in ("panels","decisions","comparison"):
        assert list(table("dogear",k))==t[k]
    origins={(z["seed"],z["panel"],z["case"]):z for z in table("homeport","visits") if z["arm"]=="off"}
    roots={z["seed"]:z for z in table("homeport","runs") if z["arm"]=="off"}
    for v in t["runs"]:
        match=roots[v["seed"]]
        assert v["policy"]==match["policy"] and v["parent"]==match["replay"]
    for v in t["cases"]:
        q=origins[v["seed"],v["panel"],v["case"]]
        for k in ("name","post","final","before","credible"):assert q[k]==v[k]
    for u in t["fits"]:
        a=[v for v in t["learning"] if (v["arm"],v["seed"])==(u["arm"],u["seed"])]
        assert [row["step"] for row in a]==list(range(1,513)) and a[-1]["final"]==u["final"]
    print("DOGEAR",len(t["fits"]),len(t["runs"]),t["decisions"])


if __name__=="__main__":check()
