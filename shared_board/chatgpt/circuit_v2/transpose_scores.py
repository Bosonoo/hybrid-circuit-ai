"""Recount the single-row exchanges. Include original misses in every panel."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from transpose_run import NEW,KEYS,CONDITIONS,link,seal,case,receipt
from caravan_scores import have,proof
from switchyard_train import FAMILIES
from switchyard_cell import METHODS,DRIVES

SWAP=("reverse","outside","cross","disabled")


def stats(choices,goal,ids):
    def correct(k,j,seq):
        raw=choices[k,j]
        return raw is not None and raw[2:]==seq
    pair=source=both=kept=drawing=perm=actors=sets=unavailable=0
    for j in ids:
        exact=original=right=ok=subject=all_stops=0
        for v in NEW:
            target=goal[v][j]
            base=target["order"]
            requested=list(base[::-1] if choices["kind"] in SWAP else base)
            row=choices[v,j]
            if row is None:
                unavailable+=1
                continue
            exact+=int(correct(v,j,requested))
            original+=int(choices["self",v,j][2:]==list(base))
            right+=int(row==[target["intent"],target["traveller"],*requested])
            ok+=int(row[0]==target["intent"])
            subject+=int(row[1]==target["traveller"])
            all_stops+=int(sorted(row[2:])==sorted(base))
            assert row[:2]==choices["self",v,j][:2]
        pair+=int(exact==2)
        source+=int(original==2)
        both+=int(exact==original==2)
        kept+=exact
        drawing+=int(right==2)
        perm+=int(ok==2)
        actors+=int(subject==2)
        sets+=int(all_stops==2)
    return dict(n=len(ids),exact=pair,original=source,paired=both,individual=kept,full=drawing,permission=perm,
          subject=actors,stops=sets,unavailable=unavailable)


def assess(t,base,model,data,folder,goal):
    refs={}
    for v in NEW:
        doc=report.read(folder/(v+".json"))
        assert doc["setting"]==data["setup"]["stamp"]
        for j,row in enumerate(doc["rows"]):
            refs[v,j]=row["outputs"][model]
    choices={}
    for r in data["rows"]:
        if r["key"]!=model:
            continue
        v,j=r["view"],r["j"]
        assert (v,j) not in choices
        ref=refs[v,j]
        assert r["state"]==ref["state"] and set(r["choices"])==set(CONDITIONS)
        if ref["links"]:
            assert r["choices"]["self"]==ref["choice"] and r["choices"]["disabled"]==ref["bypass"]
        choices[v,j]=r["choices"]
    assert len(choices)==192
    outcomes={}
    for k in CONDITIONS:
        z={addr:acts[k] for addr,acts in choices.items()}
        z.update({("self",v,j):acts["self"] for (v,j),acts in choices.items()})
        z["kind"]=k
        for r in (0,1):
            bits=stats(z,goal,range(r,96,2))
            t["panels"].append(dict(**base,model=model,condition=k,play=1-r,**bits))
            if r==0:
                outcomes[k]=bits
    for (v,j),acts in choices.items():
        names={k:("".join(map(str,a)) if a is not None else "missing") for k,a in acts.items()}
        t["items"].append(dict(**base,model=model,view=v,index=j,**names))
    return outcomes


def test(a,b):
    score=a["reverse"]
    vs=score["exact"]-b["reverse"]["exact"]
    off=score["exact"]-a["disabled"]["exact"]
    yes=int(score["exact"]>=24 and score["paired"]>=18 and min(vs,off)>=12)
    return dict(direction=score["exact"],within=vs,disabled=off,matched=score["paired"],opposite=score["full"],
                same=a["list"]["exact"],cross=a["cross"]["exact"],unrelated=a["unrelated"]["exact"],
                outside=a["outside"]["exact"],directional=yes,independent=int(yes and a["list"]["exact"]>=36))


def emit():
    lock=seal()
    assert lock=="8cca991abb71b35933398af418e23ed20d0948108385147ee37dc81132168124"
    goal={v:case(v) for v in NEW}
    t=defaultdict(list)
    for i in (1,2,3):
        for family in FAMILIES:
            p=Path("v2transpose"+family+str(i))/"result.json"
            if not have(p):
                continue
            doc=report.read(p)
            src=Path("v2switchyard"+family+str(i))
            base=dict(family=family,seed=i)
            assert doc["setup"]==dict(**base,code=receipt("transpose_run"),seal=lock,stamp=proof(src/"settings.json"),
                    sources={v:proof(src/(v+".json")) for v in NEW})
            t["settings"].append(dict(**base,seconds=doc["seconds"],result=proof(p),bits=len(doc["rows"]),
                              **report.subset(doc["setup"],"seal stamp code"),**doc["setup"]["sources"]))
            outcomes={k:assess(t,base,k,doc,src,goal) for k in KEYS}
            for drive in DRIVES:
                t["effects"].append(dict(**base,drive=drive,**test(outcomes[drive+"across"],outcomes[drive+"local"])))
    print("TRANSPOSE",len(t["settings"]),len(t["panels"]),len(t["effects"]))
    for k,rows in t.items():
        if rows:
            report.output("transpose_"+k+".csv",rows)


if __name__=="__main__":
    emit()
