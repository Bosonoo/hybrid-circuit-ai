"""CASEBOOK. Count conditional ceilings and changed answers from already scored GIFTBOX trials.

All privileged selectors are retrospective, including the one using exact
question category. None are allowed in the writer. No additional drawing,
fitting, decoding or page visits. No examples are added to the parent task.
"""
from pathlib import Path
from collections import defaultdict
import sys
import json
from hashlib import sha256
sys.path.insert(0,str(Path(__file__).resolve().parent))
import giftbox_cases as g
import giftbox_grade as grade
import report

def load(path):
    return json.loads(path.read_bytes())


def ceilings(doc,row):
    # Individual question oracles may use an answer key. The type-only
    # policy may use only the examiner question class, defined in advance.
    d,j,s,r,t,q=(row[k] for k in ("d","j","switch","route","t","q"))
    stage=doc["actions"][f"{d}{s}{r}{t}{q}"]
    words={k:g.normalized(v[j]) for k,v in stage["answers"].items()}
    opening=g.normalized(doc["inputs"][str(d)]["opening"][j])
    assert row["chosen"]==row["own" if row["look"] else "direct"]
    assert words["chosen"]==words["own" if row["look"] else "direct"]
    assert words["empty"]==words["direct"]
    assert row["chosen"]==row["direct"]+row["repair"]-row["spoil"]
    return dict(chosen=row["chosen"],direct=row["direct"],own=row["own"],
         repeat=row["own" if q==0 else "direct"],
         best=max(row["own"],row["direct"]),never=(1-row["own"])*(1-row["direct"]),
         copies=int(row["valid"] and words["chosen"]==opening),
         wrong_copy_after_good=int(row["spoil"] and row["valid"] and words["chosen"]==opening),
         lost_place_to_colour=int(q==2 and row["spoil"] and words["chosen"] in g.COLOURS),
         fixed_by_copy=int(row["repair"] and row["valid"] and words["chosen"]==opening),
         need_page=row["own"]*(1-row["direct"]),need_direct=row["direct"]*(1-row["own"]),
         rejected_need=row["own"]*(1-row["direct"])*(1-row["look"]),
         correct_both=row["own"]*row["direct"])


def measure(doc,rows):
    values={}
    sections=defaultdict(list)
    ends=defaultdict(list)
    for v in rows["answers"]:
        item=ceilings(doc,v)
        idx=tuple(v[k] for k in ("d","j","switch","route","t","q"))
        assert idx not in values
        values[idx]=dict(**item,look=v["look"],ack=v["ack"],valid=v["valid"],
                    distinct=v["different"],repair=v["repair"],spoiled=v["spoil"])
        sections[idx[-1],idx[2]].append(values[idx])
        ends[idx[:4]].append(values[idx])
    assert len(values)==576 and len(ends)==96
    assert len(sections)==6 and all(len(v)==96 for v in sections.values())
    report_rows=[]
    for (q,s),b in sections.items():
        counts={k:sum(v[k] for v in b) for k in b[0]}
        assert counts["best"]==len(b)-counts["never"]==counts["chosen"]+counts["rejected_need"]+counts["spoiled"]
        assert counts["chosen"]==counts["direct"]+counts["repair"]-counts["spoiled"]
        report_rows.append(dict(question=q,switch=s,n=len(b),**counts,
              original=int(q==0),accepted=sum(v["chosen"]*v["ack"] for v in b),
              best_accepted=sum(v["best"]*v["ack"] for v in b)))
    stats=[]
    for name in ("chosen","direct","own","repeat","best"):
        worlds={k:int(all(x[name] for x in b)) for k,b in ends.items()}
        assert all(len(b)==6 and len({x["ack"] for x in b})==1 for b in ends.values())
        verified={k:worlds[k]*ends[k][0]["ack"] for k in ends}
        starts={(d,j):int(all(verified[d,j,s,r] for s,r in g.HISTORIES)) for d in g.DRAWS for j in range(g.N)}
        clean={(d,j):int(all(worlds[d,j,s,r] for s,r in g.HISTORIES)) for d,j in starts}
        pairs=sum(starts[0,j]*starts[1,j]*ends[0,j,0,0][0]["distinct"] for j in range(g.N))
        first=[v for v in values if v[0]==0 and values[v]["distinct"]]
        twins=sum(values[k][name]*values[(1,)+k[1:]][name] for k in first)
        stats.append(dict(policy=name,n=len(values),exact=sum(v[name] for v in values.values()),
          accepted=sum(v[name]*v["ack"] for v in values.values()),
          raw_worlds=sum(worlds.values()),visits=sum(verified.values()),raw_starts=sum(clean.values()),
          complete=sum(starts.values()),complete_twins=pairs,opposed=len(first),both_correct=twins))
    assert all(r["exact"]<=stats[-1]["exact"] and r["visits"]<=stats[-1]["visits"]
               and r["complete"]<=stats[-1]["complete"] for r in stats[:-1])
    return report_rows,stats


def evidence(h,take):
    table=defaultdict(list)
    for i in (1,2,3):
        for a in g.PARENTS:
            for k in g.COURSES:
                p=h/("v2giftbox"+k+a+str(i))
                for label in g.PAGES:
                    f=p/(label+".json")
                    if not f.is_file():
                        continue
                    meta=take(f)
                    raw=p/(label+".private")
                    data=raw.read_bytes()
                    assert sha256(data).hexdigest()==meta["text"]
                    assert sha256((p/"settings.json").read_bytes()).hexdigest()==meta["settings"]
                    doc=json.loads(data)
                    rows,gate=grade.summarize(doc,label)
                    assert gate==meta["result"] and g.signature(rows)==meta["scores"]
                    view,totals=measure(doc,rows)
                    assert totals[0]["visits"]==gate["visits"] and totals[0]["exact"]==gate["exact"]
                    receipt=p/(label+"_restart.json")
                    proof=None
                    if receipt.is_file():
                        check=take(receipt)
                        assert check["input"]==sha256(f.read_bytes()).hexdigest()
                        proof=g.signature(check)
                    tag=dict(actor=a,seed=i,course=k,mode=label)
                    table["sources"].append(dict(**tag,source=g.signature(meta),text=meta["text"],
                             trials=g.signature(view),totals=g.signature(totals),restart=proof))
                    table["items"].extend(dict(**tag,**v) for v in view)
                    table["limits"].extend(dict(**tag,**v) for v in totals)
    return table


def emit():
    groups=evidence(report.DATA,lambda f:report.read(f.relative_to(report.DATA)))
    for name,rows in groups.items():
        report.output("casebook_"+name+".csv",rows)
    print("CASEBOOK",len(groups["sources"]),len(groups["items"]),len(groups["limits"]))


if __name__=="__main__":
    emit()
