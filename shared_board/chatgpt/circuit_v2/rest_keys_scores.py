"""Exact replay of the stale keyboard experiment on existing private results."""
import re
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import report
from rest_scores import score_cards


def emit():
    rows=[]
    hashes={}
    for p in sorted(report.DATA.glob("v2restkeys*/result.json")):
        m=re.fullmatch(r"v2restkeys([123])(cpu|cuda)(parent|repeat|fresh)",p.parent.name)
        if not m:
            continue
        seed,device,phase=m.groups()
        here=Path(p.parent.name)
        source=Path("v2rest"+seed)
        settings=report.read(here/"settings.json")
        earlier=report.read(source/"rest.json")
        assert settings["seed"]==int(seed)==earlier["seed"]
        assert settings["device"]==device and settings["phase"]==phase
        assert not any(settings[key] for key in ("os_input","usd","steps"))
        assert earlier["verified"] and settings["sha256"]==earlier["sha256"]
        assert earlier["checkpoint"]==settings["parent"]
        r=report.read(here/"result.json")
        score_cards(r)
        fresh=phase=="fresh"
        choices=[5,15,30,60,90,150] if fresh else [10,40,100,180]
        assert r["origin"]==(22087111 if fresh else 20231081)
        age=np.random.default_rng(r["origin"]+79).choice(choices,1000)
        assert [q["age"] for q in r["rows"]]==age.tolist()
        assert not r["fixed"] and hashes.setdefault(r["origin"],r["proof"])==r["proof"]
        base=report.read(source/"rest_novel.json")
        if device=="cuda" and phase!="parent":
            name=Path("v2restkeys"+seed+"cudaparent")/"result.json"
            if not (report.DATA/name).exists():
                continue
            base=report.read(name)
        assert (base["proof"]==r["proof"])!=fresh
        older=base["fresh"]
        after=r["fresh"]
        assert after["n"]==after["distinct"]==1000
        clean=not any(after[k] for k in ("stuck","wrong_field","buttons","moved"))
        success=r["ready"] and clean and after["complete"]>=980 and (fresh or after["complete"]>=older["complete"]-20)
        rows.append(dict(run=here.name,seed=seed,device=device,test=phase,digest=r["proof"],
            **report.subset(r,"n ready proposals moved buttons keys applied_keys seconds"),
            key_cases=sum(q["keys"]>0 for q in r["rows"]),baseline_stale="" if fresh else base["keys"],
            baseline_exact="" if fresh else older["complete"],**report.subset(after,
            "complete strict safe wrong_field stuck mistyped raw_errors"),numeric=success))
    if rows:
        report.output("rest_keys.csv",rows)
        print("verified",len(rows),"repeat and transfer panels")


if __name__=="__main__":
    emit()
