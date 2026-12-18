"""Retained old answers, paired write interventions and fresh spelling checks."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def subsets():
    all_masks=[]
    effects=[]
    for f in sorted(report.DATA.glob("v2subset*/settings.json")):
        root=f.parent.relative_to(report.DATA)
        meta=report.read(root/f.name)
        assert meta["parameter"]=="core.cfb.links.w_b" and not (meta["updates"] or meta["usd"] or meta["os_input"])
        base=dict(run=root.name,seed=meta["seed"],parent=meta["inputs"]["parent"],fit=meta["inputs"]["fit"])
        seen={}
        for n in range(0,16,4):
            path=root/f"masks_{n}.json"
            if not (report.DATA/path).is_file():
                continue
            d=report.read(path)
            assert d["verified"]==(n==0)
            assert d["order"]==[r["mask"] for r in d["fixture"]]
            for result in d["fixture"]:
                k=result["mask"]
                assert k not in seen
                assert len(result["good"])==12 and sum(result["good"])==result["exact"]
                row=dict(**base,mask=k,fixture=result["exact"],
                         missed=" ".join(str(i+1) for i,x in enumerate(result["good"]) if not x))
                for label,count in (("short",14),("long",8)):
                    tests=[r for r in d[label] if r["mask"]==k]
                    assert len(tests)==6 and all(t["n"]==len(t["answer"])==count for t in tests)
                    row.update({label+"_"+t["test"]:t["exact"] for t in tests})
                seen[k]=row
                all_masks.append(row)
        if set(seen)==set(range(16)):
            for bank in range(4):
                mask=1<<bank
                for k in ("fixture","short_late","short_corrected_late","long_late","long_corrected_late",
                         "short_drawing","short_ball"):
                    pairs=[seen[n|mask][k]-seen[n][k] for n in range(16) if not (n&mask)]
                    assert len(pairs)==8
                    effects.append(dict(**base,bank=bank,exam=k,alone=seen[mask][k]-seen[0][k],
                                  leaving_out=seen[15^mask][k]-seen[15][k],mean=sum(pairs)/8.,
                                  low=min(pairs),high=max(pairs)))
    for key,table in (("choices",all_masks),("effects",effects)):
        if table:
            report.output("subset_"+key+".csv",table)
    return len(all_masks),len(effects)


def five():
    results=[]
    replies=[]
    for f in sorted(report.DATA.glob("v2five*/settings.json")):
        root=f.parent.relative_to(report.DATA)
        meta=report.read(root/f.name)
        assert not (meta["updates"] or meta["usd"] or meta["os_input"])
        for arm,path in meta["checkpoints"].items():
            fn=root/(arm+".json")
            if not (report.DATA/fn).is_file():
                continue
            data=report.read(fn)
            base=dict(run=root.name,seed=meta["seed"],arm=arm,checkpoint=path,subject=data["subject"],
                      drawing_code=str(data["code"]))
            assert len(data["rows"])==150 and len(data["panels"])==15
            replies.extend(dict(**base,**r) for r in data["rows"])
            counts={}
            for entry in data["panels"]:
                k=entry["test"]
                good=sum(r["answer"]==r["wanted"] for r in data["rows"] if r["test"]==k)
                assert good==entry["exact"] and entry["n"]==10
                counts[k]=good
            grade=data["verdict"]
            assert grade["passed"]==(counts["late"]>=9 and counts["corrected_late"]>=9 and not grade["critical"])
            results.append(dict(**base,**counts,passed=grade["passed"],lost=str(grade["lost"]),
                                critical=str(grade["critical"])))
    if results:
        report.output("five_answers.csv",replies)
        report.output("five_panels.csv",results)
    return len(results)


def emit():
    return subsets(),five()


if __name__=="__main__":
    print(emit())
