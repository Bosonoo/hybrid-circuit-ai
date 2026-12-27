"""Verify the observed denominators, pair effects and gates without model files."""
from pathlib import Path
import sys,csv
# Same registered order as scenecheck_cases and understory, no tokenizer needed.
PANELS=("known","people","items","both")
MODES=("free","self","given","third","first","twin")

FIELDS="valid early early_rival early_tool stop length worker other name opposite tool effect right wrong mixed action event bad".split()


def summary(items):
    rows={}
    for v in items:
        z,j=int(v["z"]),int(v["j"])
        key=(v["panel"],v["mode"],z,j)
        assert key not in rows and len(v["wrote"])==len(v["seen"])==64
        a={k:int(v[k])for k in (*FIELDS,"source")}
        assert a["action"]==a["right"]*(1-a["wrong"]) and a["mixed"]==a["right"]*a["wrong"]
        assert a["event"]<=a["action"]<=a["worker"]*a["tool"] and a["event"]<=a["effect"]
        assert a["name"]+a["opposite"]<=1
        if not a["valid"]:assert not any(a.values())
        if v["mode"]=="free":assert a["valid"]and not a["source"]and a["length"]<=512
        else:assert a["length"]<=96
        if v["mode"]=="given":assert a["valid"] and not(a["early"]or a["early_rival"]or a["early_tool"])
        rows[key]=a
    assert len(rows)==4*6*24
    panels=[]
    for k in PANELS:
        for mode in MODES:
            src="free"if mode=="free"else "self"
            q=dict(panel=k,mode=mode)
            pairs=[([rows[k,mode,z,j]for z in range(2)],[rows[k,src,z,j]for z in range(2)])for j in range(12)]
            for f in FIELDS:q[f]=sum(x[f]for a,b in pairs for x in a)
            good=lambda a,f:all(x[f]for x in a)
            matched=[(a,b)for a,b in pairs if good(a,"valid") and good(b,"valid")]
            q["comparable"]=len(matched)
            for f in ("valid","name","action","event"):
                q[f+"_pairs"]=sum(good(a,f)for a,b in pairs)
                q[f+"_net_pairs"]=sum(int(good(a,f))-int(good(b,f))for a,b in matched)
                for direction,positive in (("repairs",1),("spoils",-1)):
                    q[f+"_"+direction]=sum(x[f]-y[f]==positive for a,b in matched for x,y in zip(a,b))
            q["gap"]=int(mode=="given"and q["comparable"]>=8 and q["name_net_pairs"]>=3)
            q["local"]=int(mode=="third"and q["comparable"]>=8 and q["name_net_pairs"]>=3 and
                           q["name_spoils"]<=2 and q["action_net_pairs"]>=2)
            q["credit"]=int(mode=="free"and q["action_pairs"]>=6 and q["event_pairs"]>=3)
            panels.append(q)
    return panels


def table(part):
    pack=[]
    for f in sorted((Path(__file__).parent/"metrics").glob(f"understory_{part}_???.csv")):
        with f.open(newline="",encoding="utf-8-sig")as w:pack.extend(csv.DictReader(w))
    return pack


def main():
    runs,items,read=map(table,("runs","items","panels"))
    assert 1<=len(runs)<=3 and len(runs)==len({v["seed"] for v in runs})
    assert len(items)==576*len(runs)
    expected=[]
    for r in runs:
        assert r["seed"]in ("1","2","3") and int(r["ticks"])>0
        for f in ("writer","tapes","exam","repeat","scripts","pilot"):assert len(r[f])==64
        vals=summary(v for v in items if v["seed"]==r["seed"])
        expected.extend(dict(seed=r["seed"],**{k:str(v)for k,v in q.items()}) for q in vals)
    assert expected==read
    print("UNDERSTORY",len(runs),"fits",len(items),"branches checked")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    main()
