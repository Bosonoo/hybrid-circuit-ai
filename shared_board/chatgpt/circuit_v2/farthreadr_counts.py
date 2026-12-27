"""Recompute word order, real speech, regressions and joint scores without private materials."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from farthreadr_cases import challenge,pin,old

ARMS=("parent","local","long","near","wide")
PANELS=("new","fresh","bridged","challenge")
PAIRED=("side","choose","able")
FIELDS=("winner","site","address","right","combined","said","attempt","wrong","raw","bad","limited")


def layouts(i):
    return {**old.deck(i),"challenge":[("choose",s,w)for *_,s,w in challenge(i)]}


def combine(v,size=2):
    assert len(v)%size==0
    return {k:sum(all(r[k]for r in v[b:b+size])for b in range(0,len(v),size))
            for k in ("winner","site","address","right","combined")}


def matched(target,control,size):
    assert len(target)==len(control)and len(target)%size==0
    same=lambda v:[int(all(r["combined"]for r in v[j:j+size]))for j in range(0,len(v),size)]
    assert all((r["panel"],r["j"])==(q["panel"],q["j"])for r,q in zip(target,control,strict=True))
    pair=list(zip(same(target),same(control),strict=True))
    gain=sum(x>y for x,y in pair)
    loss=sum(x<y for x,y in pair)
    return dict(net=gain-loss,repaired=gain,spoiled=loss)


def recount(data):
    runs=buckets(data["runs"],"seed","arm")
    items=buckets(data["items"],"seed","arm","panel")
    assert runs and len(items)==len(runs)*4
    result=defaultdict(list)
    parent={(r["seed"],r["arm"]):r for r in rows("runs","patchwork")if r["arm"]=="mixed"}
    for i in sorted({x[0]for x in runs}):
        tests=layouts(i)
        track={}
        saved={}
        safety=True
        for a in ARMS:
            record,=runs[i,a]
            assert record["deck"]==pin(tests)and record["writer"]==parent[i,"mixed"]["model"]
            assert record["parameters"]==52605371+(a!="parent")*8576
            if a!="parent":
                assert record["replay"]==10 and record["steps"]==1280 and record["exposure"]==40960
            control=runs[i,"local"][0]
            if a!="parent":
                assert all(record[k]==control[k]for k in ("sample","init","target"))
                assert record["words"]<=record["padded"]
            track[a]={}
            saved[a]={}
            for panel in PANELS:
                trial=items[i,a,panel]
                assert len(trial)==len(tests[panel])
                for j,r in enumerate(trial):
                    k,s,answer=tests[panel][j]
                    assert r["kind"]==k and r["j"]==j and r["prompt"]==pin(s)
                    assert r["positive"]==int(bool(answer))
                    assert r["combined"]==int(r["site"]and r["right"])
                    if k in PAIRED:
                        assert not r["site"]or r["winner"]
                    assert r["wrong"]==int(not answer and r["said"])
                    assert r["raw"]==int(not answer and r["attempt"])
                bykind={"all":trial}
                if panel=="challenge":
                    assert len(trial)==96
                    for b in (0,1):
                        bykind[("regular","held")[b]]=[r for r,q in zip(trial,challenge(i),strict=True)if q[3]==b]
                if panel in ("new","fresh"):
                    bykind.update({k:[r for r in trial if r["kind"]==k]for k in old.case.TASKS})
                    base=items[i,"parent",panel]
                    def count(v):
                        return sum(x["right"]for x in v if x["kind"]not in ("choose","side"))
                    saved[a][panel]=count(trial)-count(base)
                    if a=="wide":
                        safety=safety and all(
                            r["raw"]<=p["raw"]and r["wrong"]<=p["wrong"]and r["bad"]==0
                            for r,p in zip(trial,base,strict=True))
                step=4 if panel=="challenge"else 2
                for k,sequence in bykind.items():
                    assert len(sequence)in (24,48,96,120)
                    s=combine(sequence,step)
                    stat={q:sum(r[q]for r in sequence)for q in FIELDS}
                    result["summary"].append(dict(seed=i,arm=a,panel=panel,kind=k,n=len(sequence),
                        width=step,**stat,**{q+"_groups":z for q,z in s.items()}))
                    track[a][panel,k]=s["combined"]
                    if panel=="challenge"and a in ("parent","local","near"):
                        assert s["winner"]==0
        for panel in PANELS:
            n=4 if panel=="challenge"else 2
            for other in ARMS[:-1]:
                x,y=items[i,"wide",panel],items[i,other,panel]
                if panel in ("new","fresh"):
                    x,y=([q for q in v if q["kind"]in ("choose","side")]for v in (x,y))
                result["changes"].append(dict(seed=i,panel=panel,other=other,**matched(x,y,n)))
        wide=track["wide"]
        primary=wide["challenge","all"]
        lift=primary-max(track[q]["challenge","all"]for q in ("long","near"))
        minimum=min(wide[k,t]for k in ("new","fresh")for t in ("choose","side"))
        held=wide["challenge","held"]
        bridge=wide["bridged","all"]
        passed=(primary>=16 and held>=8 and lift>=8 and bridge>=16 and minimum>=6 and safety
                and min(saved["wide"].values())>=-3 and
                all(not q["bad"]for p in PANELS for q in items[i,"wide",p]))
        result["decision"].append(dict(seed=i,groups=primary,gain=lift,held=held,bridge=bridge,
            minimum=minimum,new=saved["wide"]["new"],fresh=saved["wide"]["fresh"],safe=int(safety),screen=int(passed)))
    return result


def verify():
    data={k:list(rows(k,"farthreadr"))for k in ("runs","items")}
    check=recount(data)
    for k,v in check.items():assert list(rows(k,"farthreadr"))==v
    print("FARTHREADR",len(data["runs"]),"actors",len(data["items"]),"answers",check["decision"])


def test():
    for i in (1,2,3):
        d=layouts(i)
        assert tuple(map(len,d.values()))==(120,120,48,96)
        assert len(set(q[0]for q in challenge(i)))==24
    def example(values):
        return [dict(j=j,panel="challenge",winner=1,site=1,address=1,right=v,combined=v)
                for j,v in enumerate(values)]
    a=example([1,1,1,1,1,1,0,1])
    b=example([1,0,1,1,1,1,1,1])
    assert matched(a,b,4)==dict(net=0,repaired=1,spoiled=1)
    assert combine(a,4)["right"]==1 and combine(b,2)["site"]==4
    print("FARTHREADR split, paired damage and swapped-order scoring passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["test"]:test()
    else:verify()
