"""LINKAGE. Retrospective recall, lateral choice and motor access on DISTRICTR."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

import report
from district_world import BUTTONS,panel,Scene,proof
from district_eval import grade,totals
from districtr_run import ARMS,INPUTS,directory,digest,signature


def analyze(world,trace):
    cam=Scene(world)
    before=[]
    after=[]
    for j,cmd in enumerate(trace["actions"]):
        if j>=cam.horizon:
            before.append(cam.xy.copy())
        error,edge=cam.apply(cmd)
        assert np.array_equal(edge,trace["edges"][j]) and np.array_equal(cam.down,trace["pressure"][j])
        assert np.array_equal(error,trace["errors"][j])
        if j>=cam.horizon:
            after.append(cam.xy.copy())
    t=cam.horizon
    pre=np.stack(before)
    post=np.stack(after)
    side=world["side"]
    right=trace["answers"][t:]==world["answer"]
    seen=right[0]
    retained=right.all(0)
    missed=~trace["edges"][t:].any(0)
    dist=np.linalg.norm(pre-BUTTONS[side],axis=2)
    reach=(dist<=2.5).any(0)
    near=(trace["errors"][t:]<=4).any(0)
    score=seen&missed
    good=retained&missed
    assert len(side)==256
    # A pair counts only if it calls for opposite keys.
    opp=side[::2]!=side[1::2]
    both=opp&good[::2]&good[1::2]
    difference=(post[-1,::2,0]-post[-1,1::2,0])*(2*side[::2]-1)
    paired=near[::2]&near[1::2]
    together=(trace["errors"][t:]<=4).reshape(len(post),-1,2).all(2).any(0)
    approach=(pre[0,:,0]-post[-1,:,0])*(1-2*side)
    # A lateral step can miss a target if the cursor starts outside the pair.
    lowered=np.linalg.norm(post[-1]-BUTTONS[side],axis=1)<dist[0]
    row=dict(n=len(seen),initial=seen,retained=retained,no_press=missed,seen_miss=score,kept_miss=good,
             opportunity=score&reach,kept_opportunity=good&reach,arrived=score&near,kept_arrived=good&near,
             improves=good&lowered,positive=good&(approach>0),negative=good&(approach<0),opposite=opp,
             pairs=both,correct=both&(difference>0),tie=both&(difference==0),wrong=both&(difference<0),
             each=both&paired,same_tick=both&together)
    return {k:int(np.sum(z)) for k,z in row.items()}


def emit():
    output=[]
    for deck in ("regular","long","added"):
        world=panel(deck)
        assert proof(world)==INPUTS[deck]
        for seed in (1,2,3):
            for arm in ARMS:
                folder=directory(Path("."),arm,seed)
                config=report.read(folder/"settings.json")
                final=report.read(folder/"result.json")
                assert signature(config)==final["plan"] and final["restart"]["exact"]
                for step in (1200,1600):
                    p=folder/f"{step}_{deck}_standard.json"
                    rec=report.read(p)
                    assert rec["exam"]==INPUTS[deck] and rec["weights"]==final["history"][step-1]["weights"]
                    archive=report.DATA/p.with_suffix(".npz")
                    assert rec["trace"]==digest(archive)
                    with np.load(archive,allow_pickle=False) as file:
                        trace={k:file[k] for k in file}
                    assert sha256(trace["actions"].tobytes()).hexdigest()==rec["checks"]["tape"]
                    assert totals(grade(world,trace))==rec["scores"]
                    counts=analyze(world,trace)
                    output.append(dict(deck=deck,seed=seed,arm=arm,step=step,**counts,trace=rec["trace"]))
    report.output("linkage_panels.csv",output)
    print("LINKAGE",len(output),"verified panels")


if __name__=="__main__":
    emit()
