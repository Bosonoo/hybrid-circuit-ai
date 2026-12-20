"""Recheck actions against the simulator, check exposures, publish every comparison."""
from collections import defaultdict
from pathlib import Path
import io
import json
from hashlib import sha256
import sys
import math
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from galleyr_scores import readfile
from districtr_run import exploration, settings,build,signature,directory,compare,digest,ARMS,INPUTS
from district_world import panel,Scene,TEST_PAIRS,practice,proof
from district_eval import grade,totals,variants


from district_scores import check_deck,gates,passes,separation,fits


def emit():
    tables=defaultdict(list)
    root=report.DATA
    run={}
    baseline={}
    decks={d:panel(d) for d in INPUTS}
    for seed in (1,2,3):
        for arm in ARMS:
            name=arm+str(seed)
            folder=directory(root,arm,seed).relative_to(root)
            cfg=readfile(folder/"settings.json")
            if not cfg:
                continue
            meta=dict(arm=arm,seed=seed)
            net=build(arm,seed)
            assert cfg==settings(arm,seed,net)
            mark=signature(cfg)
            tables["settings"].append(dict(plan=mark,**{k:v for k,v in cfg.items() if k not in ("code","exams")},
                **{"file_"+k:v for k,v in cfg["code"].items()},**{"test_"+k:v for k,v in cfg["exams"].items()}))
            trained=readfile(folder/"result.json")
            if not trained:
                continue
            assert trained["plan"]==mark and trained["restart"]["exact"]
            seq=trained["history"]
            assert len(seq)==1600 and signature(seq[100:110])==trained["restart"]["signature"]
            older=readfile(Path("v2district"+name)/"result.json")
            oldcfg=readfile(Path("v2district"+name)/"settings.json")
            assert cfg["initial"]==oldcfg["initial"] and cfg["exams"]==oldcfg["exams"]
            assert len(older["history"])==len(seq)
            for k,r in enumerate(seq,1):
                assert r["scene"]==older["history"][k-1]["scene"]
                assert (0<=r["examples"]<=r["visible"] and 0<=r["positives"]<=r["visible"])
                if k in (1,600,800,1000,1200,1400,1520,1600):
                    assert int((exploration(seed,k)>=0).sum())==r["explore"]
                assert k==r["step"] and 0<=r["right"]<=r["visible"] and 33<=r["ticks"]<=41
                assert all(math.isfinite(r[x]) for x in ("gradient","motor","pressure","identity"))
                assert baseline.setdefault((seed,k),r["scene"])==r["scene"]
                if k in (1,100,110,1200,1201,1600):
                    assert r["scene"]==proof(practice(seed,k))
            tables["updates_"+name].extend(seq)
            tables["fits"].append(dict(**meta,seconds=trained["seconds"],ticks=sum(r["ticks"] for r in seq)*48,
                verify=trained["restart"]["signature"],earlier=seq[1199]["weights"],end=seq[-1]["weights"]))
            data={}
            for step in (1200,1600):
                checkpoint=root/folder/f"save{step:04d}.pt"
                item=torch.load(checkpoint,map_location="cpu",weights_only=True)
                assert item["history"]==seq[:step] and item["plan"]==mark
                net.load_state_dict(item["model"])
                assert compare(net)==seq[step-1]["weights"]
                for name,deck in decks.items():
                    for v in variants(arm,step,name):
                        path=folder/f"{step}_{name}_{v}.json"
                        rec=readfile(path)
                        if not rec:
                            continue
                        assert rec["plan"]==mark and rec["world"]==name and rec["exam"]==INPUTS[name]
                        assert rec["intervention"]==v and rec["program"]==digest(Path(__file__).with_name("districtr_eval.py"))
                        assert rec["weights"]==seq[step-1]["weights"] and rec["step"]==step
                        assert rec["seed"]==seed and rec["arm"]==arm
                        rows=check_deck(deck,(root/path.with_suffix(".npz")).read_bytes(),rec)
                        data[step,name,v]=rec["scores"]
                        tag=dict(**meta,step=step,deck=name,view=v)
                        tables["panels"].append(dict(**tag,**rec["scores"],**rec["checks"],
                            proof=rec["trace"],program=rec["program"],seconds=rec["seconds"]))
                        if v=="standard":
                            tables["visits_"+arm+str(seed)].extend(dict(**tag,**r) for r in rows)
            all_keys={(i,d,v) for i in (1200,1600) for d in decks for v in variants(arm,i,d)}
            if set(data)!=all_keys:
                continue
            for j,t in ((1,1200),(1201,1600)):
                old=readfile(Path("v2district"+arm+str(seed))/f"{t}_regular_standard.json")
                now=data[t,"regular","standard"]
                span=seq[j-1:t]
                assert old["exam"]==INPUTS["regular"]
                tables["contrast"].append(dict(**meta,step=t,
                    positives=sum(r["positives"] for r in span),
                    labels=sum(r["visible"] for r in span),
                    guided_ticks=sum(r["examples"] for r in span),
                    **{base+m:hit[m] for m in ("first3","complete_both","recall_both","hit","early","stuck")
                       for base,hit in (("old_",old["scores"]),("new_",now))}))
            result=gates(data)
            run[arm,seed]=result
            tables["gates"].append(dict(**meta,**result))
            tables["cycles"].append(dict(**meta,**passes(data)))
            if arm!="gru":
                tables["cuts"].extend(dict(**meta,**v) for v in separation(data))
    fits(run,tables)
    for k,rows in tables.items():
        if rows:
            report.output("districtr_"+k+".csv",rows)
    print("DISTRICTR",len(tables["fits"]),"fits",len(tables["gates"]),"comparisons")


if __name__=="__main__":
    emit()
