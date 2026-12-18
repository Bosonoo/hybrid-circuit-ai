"""Validate onset probes, interaction of the two controls and current cues."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def emit():
    detailed=[]
    overview=[]
    pairs={}
    for kind in ("trail","trailline"):
        root=Path("v2"+kind+"probe")
        for p in sorted((report.DATA/root).glob("probe_*.json")):
            options=report.read(root/"settings.json")
            assert not (options["usd"] or options["os_input"] or options["updates"])
            item=report.read(root/p.name)
            seed=item["seed"]
            checkpoint=item["checkpoint"]
            assert options["checkpoints"][seed-1]==checkpoint
            model=report.read(Path(checkpoint).parent/(kind+".json"))
            assert item["sha256"]==model["sha256"] and model["seed"]==seed
            assert model["verified"] and model["fixed"]==2665 and model["added"]==15329
            assert model["stages"]==31 and model["wires"]==41 and model["keep"]==.025
            assert model["code_seed"]==2071+seed
            practice=report.read(Path(checkpoint).parent/"practice.json")
            base=report.read(Path(model["base"]).parent/"practice.json")
            assert all(practice[k]==base[k] for k in ("sha256","events","background","practice","close"))
            rows=item["rows"]
            assert len(rows)==192
            assert len({(r["prior"],r["prefix"]) for r in rows})==192
            assert set(item["history"])=={"hello","start","cup","name"}
            shared=[(r["index"],r["role"],r["form"],r["action"],r["prior"],r["prefix"]) for r in rows]
            if kind=="trail":
                pairs[seed]=(model["sha256"],shared,model["teacher"],item["history"])
            else:
                assert pairs[seed]==(model["pair"],shared,model["teacher"],item["history"])
            header=dict(method=kind,seed=seed,checkpoint=checkpoint)
            for r in rows:
                index=r["index"]
                out=r["raw"]
                assert len(out)==12 and out[index]==r["intended"] and model["roles"][index]==r["role"]
                assert r["top"]==max(out) and r["winner"]==out.index(max(out))
                assert r["quiet"]==(max(out)<=.45)
                assert r["full"]==(max(out)>=.55 and r["winner"]==index)
                detailed.append(dict(**header,**{k:v for k,v in r.items() if k!="raw"},
                            **{f"contact{j}":v for j,v in enumerate(out)}))
            stats=item["stats"]
            swings=[]
            for prompt in sorted({r["prefix"] for r in rows if r["action"]=="real"}):
                a=[z["intended"] for z in rows if z["prefix"]==prompt]
                assert len(a)==4
                swings.append(max(a)-min(a))
            assert len(swings)==12 and max(swings)==stats["maximum"] and min(swings)==stats["minimum"]
            verdict=max(swings)<=.1
            for prior,group in stats["conditions"].items():
                for action,counts in group.items():
                    subset=[x for x in rows if x["prior"]==prior and x["action"]==action]
                    assert len(subset)==12
                    actual=sum(x["full"] for x in subset)
                    assert actual==counts["full"] and sum(x["quiet"] for x in subset)==counts["quiet"]
                    if action=="real":
                        verdict=verdict and actual>=11
                    writes=sum(x["winner"]<6 and not x["quiet"] for x in subset)
                    reads=sum(x["winner"]>=6 and not x["quiet"] for x in subset)
                    assert reads+writes+counts["quiet"]==12
                    overview.append(dict(**header,prior=prior,action=action,write=writes,read=reads,
                        **counts,swing=max(swings),teacher=model["teacher"],sha256=item["sha256"]))
            assert verdict==stats["falsified"]
    if overview:
        report.output("trail_probe.csv",overview)
        report.output("trail_currents.csv",detailed)


if __name__=="__main__":
    emit()
