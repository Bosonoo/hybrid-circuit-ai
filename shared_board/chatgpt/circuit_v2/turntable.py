"""TURNTABLE. Recount interventions in the original free directions from anonymous scores."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worksheet_counts as w
from worksheet_exam import problem, LEVELS, pin
from loom_counts import rows, buckets
from report import output

GROUPS=("direction","amount","wording","imagined")


def contrast(kind):
    if kind=="direction":
        return [((p,j,0),(p,j,1))for p in LEVELS[:4]for j in range(12)]
    pairs=dict(amount=((0,1),(2,3)),wording=((0,2),(1,3)),imagined=((1,6),))[kind]
    return [((LEVELS[x],j,r),(LEVELS[y],j,r))for x,y in pairs for j in range(12)for r in (0,1)]


def one(table,key):
    entries=table[key]
    questions={z["kind"]:z for z in entries}
    sample=problem(*key)
    audit=w.review(entries,sample)
    # In a real transfer the two relevant quantities are n-k and n+k.
    # In an imagined one the correct amount is n.
    record=questions["count"]
    n,k=sample["n"],sample["k"]
    supported={pin(str(n+k)),pin(str(n-k))}
    return dict(sample=sample,record=record,score=audit,
                unsupported=int(record["symbol"]not in supported or record["bad"] or not record["ended"]))


def twin(table,a,b,kind):
    m,n=one(table,a),one(table,b)
    x,y=m["sample"],n["sample"]
    assert x["left"]==y["left"]and x["right"]==y["right"]and x["thing"]==y["thing"]
    assert x["n"]==y["n"] and (x["k"]!=y["k"])==(kind=="amount")
    assert (x["rev"]!=y["rev"])==(kind=="direction")
    if kind!="wording":assert x["questions"][-1]==y["questions"][-1]
    else:assert x["questions"][-1]!=y["questions"][-1]
    q,r=m["record"],n["record"]
    same=q["symbol"]==r["symbol"]
    required=q["target"]!=r["target"]
    assert required==(kind!="wording")
    u,v=m["score"],n["score"]
    direct=int(u["calc"] and v["calc"]) if kind!="imagined" else 0
    given=int(u["gave"]and v["gave"])
    return dict(needed=int(required),changed=int(not same),base_changed=int(q["base"]!=r["base"]),
           first_changed=int(q["initial"]!=r["initial"]),correct=u["amount"]+v["amount"],
           both=u["amount"]*v["amount"],direct=direct,direct_same=direct*same,
           giver=given,giver_same=given*same,roles=u["roles"]*v["roles"],
           strict=u["strict"]*v["strict"],equal_names=u["same_person"]+v["same_person"],
           unsupported=m["unsupported"]+n["unsupported"] if kind!="imagined"else 0,
           on_second=v["amount"],raw_quiet=u["raw"]+v["raw"],bad=u["bad"]+v["bad"])


def recount(study):
    answers=list(rows("answers",study))
    reports={(r["seed"],r["arm"]):r for r in rows("origins",study)}
    arms=buckets(answers,"seed","arm")
    assert set(arms)==set(reports)and arms
    summary=[]
    for key,values in arms.items():
        assert reports[key]["answers"]==pin(values) and len(values)==936
        data=buckets(values,"panel","j","rev")
        assert len(data)==192
        for k in GROUPS:
            ids=contrast(k)
            assert len(ids)==len(set(ids))==(24 if k=="imagined"else 48)
            paired=[twin(data,u,v,k)for u,v in ids]
            totals={f:sum(z[f]for z in paired)for f in paired[0]}
            summary.append(dict(study=study,seed=key[0],arm=key[1],test=k,pairs=len(ids),
                            **totals,receipt=pin(paired)))
    return summary


def run(studies,write):
    all_results=[]
    for name in studies:
        assert name in ("worksheet","pairwork")
        all_results.extend(recount(name))
    prior=list(rows("summary","turntable"))
    if write:
        assert all(r in all_results for r in prior)
        output("turntable_summary_001.csv",all_results)
    assert list(rows("summary","turntable"))==all_results
    for r in all_results:
        print(r["seed"],r["arm"],r["test"],r["changed"],r["correct"],r["both"],r["direct"],r["direct_same"])


if __name__=="__main__":
    studies=sys.argv[1:]or list(dict.fromkeys(r["study"]for r in rows("summary","turntable")))
    assert studies
    run(studies,len(sys.argv)>1)
