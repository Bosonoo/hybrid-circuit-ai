"""Read the published scoring tables and apply the registered R3SAMPLE tests.

Standard library. One row per reader and seed. Worst case over primary
panels for each pass condition. Positive saving is fewer fine samples.
"""
from pathlib import Path
from statistics import mean
import csv
import json
from collections import Counter

ROOT=Path(__file__).resolve().parent/"results"/"R3SAMPLE"
MAIN=("plain","mixed","nearest","extra","alias")


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return [{k:v if k in ("model","style","other") else float(v) if v else None
                 for k,v in row.items()} for row in csv.DictReader(f) if row["style"] in MAIN]


def write(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def decide(root=ROOT):
    table=read(root/"per_panel.csv")
    contrasts=read(root/"differences.csv")
    result=[]
    for family in "CG":
        for seed in (1,2,3):
            rows=[r for r in table if r["seed"]==seed and r["model"]==family+"future"]
            diff=[r for r in contrasts if r["seed"]==seed and r["model"]==family]
            assert len({(r["style"],r["salt"]) for r in rows})==len(rows)==10
            def against(controls,measure,condition=MAIN):
                take=[r[measure] for r in diff if r["other"] in controls and r["style"] in condition]
                assert len(take)==len(controls)*len(condition)*2
                return min(take)
            kept=against(["six"],"complete")
            gained=against(["one"],"complete",["alias"])
            loss=against(["shuffled"],"error")
            checks=sum(int(r["checked"]) for r in rows)
            passed=sum(int(r["accepted"]) for r in rows)
            adaptive=passed==10 and kept>=-2 and gained>=20
            metrics={}
            for ctl in ("now","confidence"):
                won=against([ctl],"complete",["alias"])
                saved=against([ctl],"saved")
                worst=against([ctl],"complete")
                metrics[ctl+"_alias_gain"]=won
                metrics[ctl+"_least_saved"]=saved
                metrics[ctl+"_least_gain"]=worst
            controls=["now","confidence"]
            retains=against(controls,"complete")>=-2
            cheaper=against(controls,"saved")>=.30
            better=against(controls,"complete",["alias"])>=3 and against(controls,"saved")>=-.75
            predictive=loss>0 and retains and (cheaper or better)
            result.append(dict(family=family,seed=seed,panels=10,accepted=passed,checks=checks,
                complete_mean=mean(r["complete"] for r in rows),mean_looks=mean(r["looks"] for r in rows),
                worst_over_six=kept,worst_alias_over_one=gained,worst_shuffled_error_gain=loss,
                **metrics,adaptive=int(adaptive),incremental_value=int(predictive)))
    write(root/"decisions.csv",result)
    return result


def disagreements(root=ROOT):
    # A descriptive replay. Compare the first decision to forced six
    # on exactly the same unaltered eyes. All outcomes remain in the panel scores.
    items=[]
    for tag in sorted(root.glob("*_test.json")):
        raw=json.loads(tag.read_text(encoding="utf-8"))
        for d in raw["data"]:
            for t in d["trials"]:
                first,full=[t["arms"][m] for m in ("future","six")]
                for i,(x,y) in enumerate(zip(first["ready"]["code"],full["ready"]["code"],strict=True)):
                    if x==y:
                        continue
                    k=first["steps"][i]
                    items.append(dict(model=raw["tag"],salt=d["salt"],style=t["style"],turn=t["turn"],
                        row=i,looks=k,choice=x,six=y,confidence=first["prob"][i][k-1],
                        change=first["delta"][i][k-1],next_similarity=t["path"][i][k][4]))
    write(root/"disagreements.csv",items)
    return Counter((r["model"],r["choice"],r["six"],r["looks"]) for r in items if r["style"]=="alias")


if __name__=="__main__":
    print(disagreements())
    for row in decide():
        print(row)
