"""BELLWIRE. Distinguish a command preference from retrieval and prose delivery."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from switchplate_counts import rows,buckets,pin,changed
from cuepostr_cases import controlled,deck

SOURCES=("ballotboxrlive","sparekeylive")
KEYS=("seed","order","wording","test","j","case","target","roleid","preference","site","prompt",
      "response","attempt","ready","done","quiet","later","ok","whole","bad","raw","correct","facts","strict")
BITS=("preference","opened","held","contact","person","place","internal","quiet","short","correct",
      "facts","need","use","effect","finish","matching","strict","later","whole","bad","raw")
FIELDS=("runs","items")


def identify(v):
    if not v["preference"]:return "role"
    if v["whole"]:return "done"
    if v["target"]==1:return "silence"
    if not v["opened"]and not v["internal"]:return "closed"
    if not v["internal"]:return "address"
    if v["quiet"]:return "mute"
    if v["target"]==2:return "answer"
    if v["short"]:return "short"
    if not v["facts"]:return "facts"
    if not v["need"]:return "problem"
    if not v["use"]:return "act"
    if not v["effect"]:return "effect"
    return "later"


def total(runs,items):
    assert runs
    ids={k:buckets((q for q in rows("orders",k)if q["phase"]=="after"),"seed")for k in SOURCES}
    source={k:{v["seed"]:v for v in rows("runs",k)}for k in SOURCES}
    records=buckets(items,"seed","source")
    assert len(records)==len(runs)
    summary=[];errors=[];pairs=[]
    for r in runs:
        i,k=r["seed"],r["source"]
        data=records[i,k]
        ref=source[k][i]
        assert len(data)==288 and r["exam"]==ref["exam"]and r["repeat"]==ref["repeat"]and r["model"]==ref["model"]
        assert pin(data)==r["items"]
        assert len({(v["j"],v["order"],v["test"],v["wording"])for v in data})==288
        for v,x in zip(data,ids[k][i,],strict=True):
            assert all(v[q]==x[q]for q in KEYS)
            j=v["case"]
            assert j==48+4*v["j"]+v["j"]%4
            a,line,y=list(controlled(deck()[j],j-48,v["wording"],v["test"]))[v["order"]]
            assert pin((line,))==v["prompt"]and y==v["target"]and a==v["order"]
            assert v["internal"]==v["contact"]*v["person"]*v["place"]
            assert v["preference"]==int(v["roleid"]==v["target"])
            assert 0<=v["current"]<=1000000
        for (y,),selection in sorted(buckets(data,"target").items()):
            tag=dict(seed=i,source=k,target=y)
            assert len(selection)==96
            for name,fn in (("all",lambda t:True),("role",lambda t:t["preference"]),
                            ("role_contact",lambda t:t["preference"]and t["internal"]),
                            ("role_no_contact",lambda t:t["preference"]and not t["internal"])):
                g=[v for v in selection if fn(v)]
                summary.append(dict(**tag,scope=name,n=len(g),**{s:sum(v[s]for v in g)for s in BITS}))
            for (e,),g in sorted(buckets([dict(**v,why=identify(v))for v in selection],"why").items()):
                errors.append(dict(**tag,reason=e,n=len(g)))
            if k==SOURCES[1]:
                previous=[v for v in records[i,SOURCES[0]]if v["target"]==y]
                assert all(v["prompt"]==q["prompt"]for v,q in zip(previous,selection,strict=True))
                for s in BITS[:-1]:pairs.append(dict(seed=i,target=y,metric=s,**changed(previous,selection,s)))
    return dict(summary=summary,miss=errors,changes=pairs)


def verify():
    table=total(*(list(rows(k,"bellwire"))for k in FIELDS))
    for key,values in table.items():assert list(rows(key,"bellwire"))==values,key
    for v in table["summary"]:
        if v["target"]==0 and v["scope"]=="role":print("BELLWIRE",v)


if __name__=="__main__":verify()
