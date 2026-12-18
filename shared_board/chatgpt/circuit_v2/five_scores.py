"""Longer names on the direct native CFB port."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def emit():
    rows=[]
    totals=[]
    for f in sorted(report.DATA.glob("v2five*/settings.json")):
        info=report.read(f.relative_to(report.DATA))
        assert not (info["os_input"] or info["usd"] or info["updates"])
        original=None
        for model,path in info["checkpoints"].items():
            p=f.parent/(model+".json")
            if not p.is_file():
                continue
            case=report.read(p.relative_to(report.DATA))
            judgements={(r["test"],r["name"]):r for r in case["rows"]}
            assert len(judgements)==len(case["rows"])==150
            if model=="dock":
                original=judgements
            assert original and judgements.keys()==original.keys()
            got=case["verdict"]
            skipped=[]
            meta=dict(run=f.parent.name,seed=info["seed"],model=model,checkpoint=path,sha256=info["digests"][model])
            for key,x in judgements.items():
                prior=original[key]
                assert x["wanted"]==prior["wanted"] and x["prompt"]==prior["prompt"]
                assert x["exact"]==(x["answer"]==x["wanted"])
                if prior["exact"] and not x["exact"]:
                    skipped.append(list(key))
                rows.append(dict(**meta,**x))
            assert sorted(skipped)==sorted(got["lost"])
            assert sorted(r for r in skipped if r[0].endswith(("ball","drawing")))==sorted(got["critical"])
            for label,target in (("late","late"),("corrected","corrected_late")):
                assert got[label]==sum(t==target and k["exact"] for (t,_),k in judgements.items())
            assert got["passed"]==(min(got["late"],got["corrected"])>=9 and not got["critical"])
            totals.append(dict(**meta,**got,seconds=case["seconds"]))
    if totals:
        report.output("five_verdict.csv",totals)
        report.output("five_names.csv",rows)


if __name__=="__main__":
    emit()
