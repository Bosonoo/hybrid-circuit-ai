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
from district_run import settings,build,signature,directory,compare,digest,ARMS,INPUTS
from district_world import panel,Scene,TEST_PAIRS,practice,proof
from district_eval import grade,totals,variants


def check_deck(world,raw,doc):
    assert sha256(raw).hexdigest()==doc["trace"]
    with np.load(io.BytesIO(raw),allow_pickle=False) as saved:
        values={key:saved[key] for key in saved.files}
    w=Scene(world)
    assert values["actions"].shape==(w.length,w.n,3)
    assert values["answers"].shape==(w.length,w.n)
    assert np.all((values["answers"]>=0)&(values["answers"]<6))
    assert sha256(values["actions"].tobytes()).hexdigest()==doc["checks"]["tape"]
    for j,y in enumerate(values["actions"]):
        e,new=w.apply(y)
        assert np.array_equal(e,values["errors"][j])
        assert np.array_equal(new,values["edges"][j])
        assert np.array_equal(w.down,values["pressure"][j])
    if doc["intervention"]=="standard" and w.horizon<w.length:
        assert doc["checks"]["replay"]
    rows=grade(world,values)
    assert totals(rows)==doc["scores"]
    return rows


def gates(data):
    early=[data[1200,d,"standard"] for d in ("regular","long","isolated")]
    recent=[data[1600,d,"standard"] for d in ("regular","long","isolated")]
    old=[v["complete_both"] for v in early]
    new=[v["complete_both"] for v in recent]
    keep=all((x-y)*100<=2*TEST_PAIRS for x,y in zip(old,new,strict=True))
    safe=not any(x["stuck"]+x["early"] for x in early+recent+[data[1600,"added","standard"]])
    main=min(old[:2])*100>=80*TEST_PAIRS and old[2]*100>=95*TEST_PAIRS
    final=min(new[:2])*100>=80*TEST_PAIRS and new[2]*100>=95*TEST_PAIRS
    return dict(regular=old[0],long=old[1],isolated=old[2],regular_new=new[0],long_new=new[1],
                isolated_new=new[2],added_prior=data[1200,"added","standard"]["complete_both"],
                added=data[1600,"added","standard"]["complete_both"],kept=keep,
                start=main,finish=final,safe=safe,passed=keep and safe and main and final)


def passes(data):
    def delta(k,w="recall_both"):
        return data[1200,k,"extra"][w]-data[1200,k,"standard"][w]
    return dict(memory=delta("long"),ordinary=delta("regular"),actions=delta("long","complete_both"),
                ordinary_actions=delta("regular","complete_both"),
                gain=100*delta("long")>=5*TEST_PAIRS and 100*delta("regular")>=-2*TEST_PAIRS)


def separation(data):
    def damage(a,kind,metric):
        return data[1200,kind,"standard"][metric]-data[1200,kind,a][metric]
    rows=[]
    for k in ["off0","off1","off2","off3","between"]:
        loss=damage(k,"long","recall_both")
        motor=damage(k,"isolated","complete_both")
        rows.append(dict(cut=k,loss=loss,motor=motor,selectivity=loss-motor))
    return rows


def fits(run,tables):
    for tag in ARMS:
        records=[r for r in tables["cuts"] if r["arm"]==tag and r["cut"]!="between"]
        if len(records)==12:
            memory=[]
            hand=[]
            for region in range(4):
                dif=[v["selectivity"] for v in records if v["cut"]=="off"+str(region)]
                assert len(dif)==3
                if min(dif)*100>10*TEST_PAIRS:
                    memory.append(region)
                if max(dif)*100< -10*TEST_PAIRS:
                    hand.append(region)
            tables["separation"].append(dict(arm=tag,selective=len(memory)>0 and len(hand)>0,
                memory=" ".join(map(str,memory)),motor=" ".join(map(str,hand))))
    for seed in (1,2,3):
        for baseline,group in (("balanced","local"),("feedback","both")):
            if (group,seed) not in run or (baseline,seed) not in run:
                continue
            b,x=run[baseline,seed],run[group,seed]
            diff={k:x[k]-b[k] for k in ("regular","long","isolated")}
            good=100*min(diff["regular"],diff["long"])>=5*TEST_PAIRS and 100*diff["isolated"]>=-2*TEST_PAIRS
            tables["regional"].append(dict(seed=seed,baseline=baseline,group=group,**diff,passed=good))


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
            for k,r in enumerate(seq,1):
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
                        assert rec["intervention"]==v and rec["program"]==digest(Path(__file__).with_name("district_eval.py"))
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
            result=gates(data)
            run[arm,seed]=result
            tables["gates"].append(dict(**meta,**result))
            tables["cycles"].append(dict(**meta,**passes(data)))
            if arm!="gru":
                tables["cuts"].extend(dict(**meta,**v) for v in separation(data))
    fits(run,tables)
    for k,rows in tables.items():
        if rows:
            report.output("district_"+k+".csv",rows)
    print("DISTRICT",len(tables["fits"]),"fits",len(tables["gates"]),"comparisons")


if __name__=="__main__":
    emit()
