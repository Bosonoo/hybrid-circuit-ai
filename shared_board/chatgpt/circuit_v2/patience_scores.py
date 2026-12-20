"""Check every observed proposal, score fixed budgets and all rotated schedules."""
from collections import defaultdict
import math
import random
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from patience_run import curve,optimum,chosen,rates,tag,atlas,stamp,PENALTY
from patience_world import SEED,TEST,make,seal
from patience_cell import N
from nickname_scores import measure,verify
import report


def allocation(rows):
    assert len(rows)==72
    total=[sum(r["hits"][k] for r in rows) for k in range(N)]
    budget=sum(r["chosen"] for r in rows)
    ordered=sum(r["hits"][r["chosen"]-1] for r in rows)
    order=list(range(len(rows)))
    random.Random(SEED).shuffle(order)
    shifts=[]
    for n in range(1,len(rows)):
        shifted=[rows[order[(j+n)%len(rows)]]["chosen"] for j in range(len(rows))]
        assert sum(shifted)==budget
        shifts.append(sum(rows[b]["hits"][k-1] for b,k in zip(order,shifted,strict=True)))
    cost=budget/len(rows)
    matched=math.ceil(cost)
    avg=sum(shifts)/len(shifts)
    passed=bool(cost<=4 and ordered>=total[-1]-3 and ordered-avg>=12 and ordered>=total[matched-1]+4)
    return dict(proposals=ordered,mean=cost,cycles=budget,max16=total[-1],fixed4=total[3],
                match=matched,equal=total[matched-1],shifted=avg,best=max(shifts),worst=min(shifts),
                useful=passed),shifts


def inspect(row,d,phase):
    assert row["scene"]==stamp(d) and row["label"]==d["label"] and row["phase"]==phase
    for k in ("residual","hits","preserved","hashes"):
        assert len(row[k])==N
    assert all(0<=v<=5 for v in row["hits"])
    assert all(v in (0,1) for v in row["preserved"])
    assert all(math.isfinite(v) and v>=0 for v in row["residual"])


def emit():
    abc,letters=atlas(report.DATA)
    sections=defaultdict(list)
    trials=make()
    for i in (1,2,3):
        for f in ("PD4","GP4"):
            label=tag(f,i)
            sub=Path("v2patience"+label)
            key=dict(seed=i,form=f,arm=label)
            if not (report.DATA/sub/"settings.json").is_file():
                continue
            plan=report.read(sub/"settings.json")
            parent=report.read(Path("v2tableaur"+f.lower()+"clock"+str(i)+"paired")/"fit.json")
            assert plan["tag"]==label and plan["source"]==rates() and plan["world"]==seal()
            assert plan["origin"]==parent["sha256"] and plan["hand"]["sight"]==parent["lens"]
            assert plan["cost"]==PENALTY and plan["alphabet"]==parent["alphabet"]==letters
            assert plan["initial"]==4 and plan["maximum"]==N
            if not (report.DATA/sub/"fit.json").is_file():
                continue
            fit=report.read(sub/"fit.json")
            assert fit["digest"]==stamp(plan) and len(fit["rows"])==48
            assert fit["grid"]==curve(fit["rows"]) and fit["best"]==optimum(fit["grid"])
            for j,row in enumerate(fit["rows"]):
                inspect(row,trials["train"][j//2],("change","sham")[j%2])
                sections["calibration"].append(dict(**key,condition=row["label"],scene=row["scene"],
                        phase=row["phase"],correct=" ".join(map(str,row["hits"])),
                        residual=" ".join(repr(v) for v in row["residual"])))
            settings={k:v for k,v in plan.items() if k not in ("seed","tag","form","source","hand","world")}
            sections["fits"].append(dict(**key,**settings,**fit["best"],seconds=fit["seconds"],
                **plan["world"],**plan["source"],**{"hand_"+k:v for k,v in plan["hand"].items()},
                receipt=stamp(fit)))
            for row in fit["grid"]:
                sections["grid"].append(dict(**key,**row))
            threshold=fit["best"]["setting"]/100
            by_id=defaultdict(list)
            allrows=[]
            complete=[]
            for d in trials["test"]:
                name=d["label"]+str(d["group"])
                if not (report.DATA/sub/(name+".json")).is_file():
                    continue
                a=report.read(sub/(name+".json"))
                assert a["config"]==stamp(fit)
                verify(report.DATA,sub/(name+".npz"),a,abc,d)
                by_id[d["label"]].append(a)
                details=dict(**key,letters=d["label"],scene=d["group"],roles=d["condition"])
                sections["histories"].append(dict(**details,whole=a["passed"],proof=a["scene"],
                    trace=a["trace"],time=a["time"],analysis=a["analysis"],**a["movie"]))
                for r in a["answers"]:
                    sections["turns_"+label].append(dict(**details,**r))
                for card in a["cards"]:
                    sections["cards"].append(dict(**details,**card))
                assert len(a["controls"])==2
                complete.append(a["passed"])
                for p,r in enumerate(a["controls"],1):
                    phase=("","change","sham")[p]
                    inspect(r,d,phase)
                    assert r["chosen"]==chosen(r,threshold)
                    assert r["hits"][r["chosen"]-1]==sum(v["intent"] for v in a["answers"] if v["stage"]==phase)
                    allrows.append(r)
                    for k in range(N):
                        sections["fixed_"+str(i)].append(dict(**details,phase=phase,cycles=k+1,
                            selected=int(r["chosen"]==k+1),residual=r["residual"][k],correct=r["hits"][k],
                            unaffected=r["preserved"][k],proposals=r["hashes"][k]))
            panels={k:measure(v) for k,v in by_id.items()}
            for k,v in panels.items():
                sections["panels"].append(dict(**key,letters=k,**v))
            if (report.DATA/sub/"end.json").exists() and len(complete)==36:
                assert report.read(sub/"end.json")==dict(complete=complete,config=stamp(fit))
                panel,shifts=allocation(allrows)
                joint=all(panels[k]["gate"] for k in TEST)
                sections["decisions"].append(dict(**key,**panel,gate=joint,passed=joint and panel["useful"]))
                for n,count in enumerate(shifts,1):
                    sections["rotations"].append(dict(**key,shift=n,correct=count,work=panel["cycles"]))
    for name,rows in sections.items():
        report.output("patience_"+name+".csv",rows)
    print("PATIENCE",len(sections["fits"]),"fits",len(sections["histories"]),"histories",
          len(sections["decisions"]),"decisions")


if __name__=="__main__":
    emit()
