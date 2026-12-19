"""Registered comparisons on unseen roles, unrelated dialogue and permitted actions."""
from functools import lru_cache
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import bind_scores
import inlay_scores


def program(x,y,within):
    a=x["config"]
    b=y["config"]
    keys="seed size alphabet origin batch length peak target clip optimizer brief stop interval precision count parts"
    assert all(a[k]==b[k] for k in keys.split())
    assert a["seed"] in [1,2,3] and a["size"]=="medium" and a["batch"]==16
    assert a["parts"]=="2,1,3" and a["target"]==12000 and a["peak"]==.00036
    assert a["length"]==256 and a["stop"]==3 and a["interval"]==1000
    for c in (a,b):
        assert c["answers"] and c["brief"] and c["warm"]==250 and c["weave"] and c["shares"]==[5,3,8]
    if within:
        assert a["kind"]=="rivet" and b["kind"]=="drain" and a["data"]==b["data"]
    else:
        assert a["kind"]==b["kind"]=="rivet" and a["data"]!=b["data"] and a["cast"] and not b.get("cast")
    return all(v["info"]["last"]==12000 and (
        v["info"]["replay"]==40960 if a["seed"]==1 else v["info"]["first"]==0) for v in (x,y))


def long_test(run):
    p=Path("v2workspacepaper")/("inlay_"+run+".json")
    if not (report.DATA/p).is_file():
        return
    rows=inlay_scores.score(p)[1]
    return {(s["depth"],s["mode"]):s["all_right"] for s in rows if s["arm"]=="intact"}


def compare(x,y,successor=False):
    matched=program(x,y,not successor)
    if any(v["scope"] is None for v in (x,y)):
        return
    role=x["quartets"]-y["quartets"]
    gap=x["scope"]-y["scope"]
    prior=x["mixed"]-y["mixed"]
    new=x["fresh"]-y["fresh"]
    literal=len(x["old"]-y["old"])+len(x["extra"]-y["extra"])
    scope_risk=len(x["scope_risks"]-y["scope_risks"])
    clean=not literal and not scope_risk and x["broad"]<=y["broad"]
    inquiry=at0=at2048=margin=""
    preserve=prior>=-12 and new>=-6
    if successor:
        if any(v.get("long") is None or v["north"] is None for v in (x,y)):
            return
        inquiry=x["north"]-y["north"]
        at0=x["long"][0,"follow"]
        at2048=x["long"][2048,"follow"]
        margin=at2048-y["long"][2048,"follow"]
        preserve=preserve and gap>=-7 and inquiry>=-6
        clean=clean and x["north_risk"]<=y["north_risk"]
        primary=role>=4 and margin>=4
    else:
        primary=role>=4 and gap>=20
    return dict(role=x["quartets"],gain_role=role,immediate=at0,late=at2048,gain_late=margin,
                scope=x["scope"],gain_scope=gap,gain_north=inquiry,gain_mixed=prior,gain_320=new,
                added_literal=literal,added_scope=scope_risk,no_new=clean,retained=preserve,complete=matched,
                primary=primary,numeric=matched and primary and clean and preserve)


def emit():
    from tokenizers import Tokenizer
    dest=report.DATA/"v2workspacepaper"
    if not (dest/"weaverivetwide1.json").is_file():
        return
    codec=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    @lru_cache(None)
    def get(k):
        record=bind_scores.row(k,codec)
        if record is not None:
            record["long"]=long_test(k)
        return record
    summary=[]
    for a,b,change in (("weaverivet","weavedrain",False),("cast","castoff",False),("cast","weaverivet",True)):
        rows=[]
        for i in (1,2,3):
            r,f=a+"wide"+str(i),b+"wide"+str(i)
            x,y=get(r),get(f)
            if x and y:
                v=compare(x,y,change)
                if v:
                    rows.append(dict(run=r,control=f,seed=i,curriculum=change,**v))
        verdict=bind_scores.verdict(rows)
        print(a,b,len(rows),verdict)
        summary.extend(dict(v,decision=verdict) for v in rows)
    if summary:
        report.output("books_cast.csv",summary)


if __name__=="__main__":
    emit()
