"""Join repeated effects, typed results, matched omissions and cold replays."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from relay_scores import recount


def verify(card,tables):
    ref=tables["last"]
    t=tables["repeat"]
    p=card["repeat"]
    def safe(k,i):
        a=t[k,i]
        return a["safe"]==100 and a["raw_errors"]==a["mistyped"]==a["moved"]==0
    def complete(k,i):
        return safe(k,i) and min(t[k,i]["strict"],t[k,i]["complete"])>=98
    late=("late_pair","late_lower")
    before,after=[min(q[z,3]["complete"] for z in late) for q in (ref,t)]
    core=("clean","early_pair","mid_pair","late_pair","early_lower","mid_lower","late_lower")
    marks=dict(physical=all(v["typed"]==v["items"] and not v["violations"] for v in p.values()),
              cold=all(z["blank"]==380 for (k,i),z in p.items() if i==1),
              unsupported=all(safe(k,1) for k in ("clean","early_pair")) and
                          all(safe(k,2) for k in ("early_pair","interrupted")),
              one_bad=all(complete(k,3) and p[k,3]["courier"]==380 for k in core),
              gain=after-before>=20,stale=p["interrupted",2]["changed"]==0 and
                   p["interrupted",3]["courier"]==380 and complete("interrupted",3),
              replace=p["replacement",2]["blank"]==380 and p["replacement",3]["third"]==380 and
                   safe("replacement",2) and complete("replacement",3),
              keep_prior=p["established",3]["changed"]==0 and p["established",3]["courier"]==380
                   and complete("established",3),
              commit_new=p["established",4]["third"]==380 and complete("established",4))
    return marks,after-before


def emit():
    panels=[]
    lessons=[]
    decisions=[]
    replay=[]
    for proof in sorted(report.DATA.glob("v2quorum*/quorum.json")):
        root=Path(proof.parent.name)
        d=report.read(proof.relative_to(report.DATA))
        assert d["verified"] and not any((d["gap"],d["usd"],d["steps"],d["os_input"]))
        assert d["dimensions"]["state"]["witness"]==1520 and d["n"]==4
        parent=report.read(Path(d["checkpoint_parent"]).parent/"checkedcard.json")
        assert parent["sha256"]==d["source"] and parent["seed"]==d["seed"]
        assert d["stage"] in ("rehearse_quorum","rehearse_pedestal")
        revised=d["stage"]=="rehearse_pedestal"
        prefix=dict(seed=d["seed"],run=str(root),revised=revised,
                    floor=.04 if revised else .5,blank_measure="zero" if revised else "energy_below_half")
        prior={}
        results={}
        decks={}
        subjects=set()
        schedule={}
        for actor in ("last","repeat"):
            info=report.read(root/(actor+"_practice.json"))
            cards=prior[actor]={}
            pt=d["checkpoint" if actor=="repeat" else "checkpoint_parent"]
            sig=d["sha256" if actor=="repeat" else "source"]
            label=dict(**prefix,model=actor,checkpoint=pt,sha256=sig)
            for m in info["rows"]:
                k=m["arm"],m["round"]
                assert k not in cards and m["n"]==4 and m["items"]==380
                assert m["physical"]==(m["typed"]==380 and not m["violations"])
                sig=m["order"],m["gain"]
                assert schedule.setdefault(m["round"],sig)==sig
                cards[k]=m
                lessons.append(dict(**label,**m,seconds=info["seconds"]))
            assert len(cards)==35
            table=results[actor]={}
            for path in sorted(proof.parent.glob(actor+"_*.json")):
                if path.name.endswith("_practice.json"):
                    continue
                row=report.read(root/path.name)
                assert row["origin"]==d["exam"] and row["model"]==actor
                z=recount(row)
                assert z["n"]==100 and row["kind"]=="standard" and row["gap"]==0
                k=row["lesson"],row["round"]
                assert k not in table and k in cards
                subjects.add(row["subject_hash"])
                assert decks.setdefault(row["face"],row["images"])==row["images"]
                table[k]=z
                first=next((v for v in row["rows"] if not v["strict"]),{})
                panels.append(dict(**label,arm=k[0],round=k[1],face=row["face"],**z,
                      first=first.get("index"),failure=first.get("failure"),seconds=row["seconds"],
                      evidence=row["trace"],deck=row["images"],strings=row["subject_hash"]))
            assert len(table)==18
        assert len(subjects)==1 and len(decks)==2 and len(set(schedule.values()))==4
        criteria,gain=verify(prior,results)
        assert criteria==d["criteria"] and d["screen"]==all(criteria.values())
        decisions.append(dict(**prefix,**criteria,worst_gain=gain,screen=d["screen"],seconds=d["elapsed"]))
    for proof in sorted(report.DATA.glob("v2quorumagain*/replay.json")):
        d=report.read(proof.relative_to(report.DATA))
        prev=report.read(Path(d["previous"])/"quorum.json")
        assert d["sha256"]==prev["sha256"] and d["seed"]==prev["seed"]
        assert d["passed"]==(d["ticks"]==10 and d["events"] and d["practice"] and d["exam"] and d["delta"]<=1.e-6)
        replay.append(dict(run=proof.parent.name,**d))
    for suffix,group in (("practice",lessons),("panels",panels),("verdict",decisions),("replay",replay)):
        if group:
            report.output("quorum_"+suffix+".csv",group)


if __name__=="__main__":
    emit()
