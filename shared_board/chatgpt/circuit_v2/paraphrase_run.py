"""PARAPHRASE. Run with no teacher access and verify the original baseline."""
from pathlib import Path
import argparse
import time
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from paraphrase_fit import (folder,prior,read,digest,signature,open_body,deploy,MODES,BODIES,
                            freeze,stamp,SEAL,digest_array,vector,stimuli,save)
from paraphrase_cases import BLIND,ORIGINAL
from dovetail_cases import EPISODES
from dovetail_run import (prefixes,matrix,row_replay,save as write_trace)

SPEAKERS=("frozen",*MODES)
DECKS=(*ORIGINAL,*BLIND)
MAP=dict(near="plain",later="delay")


def config(settings,weights):
    return dict(settings=signature(settings),weights=weights,
            sources={k:digest(Path(__file__).with_name(k+".py")) for k in
                  ("dovetail_cell","dovetail_run","paraphrase_run")},
            panels=list(DECKS),body=list(SPEAKERS),seal=SEAL)


def baseline(trace,exposure,ref,key,x):
    # Compare every decision, every spelling and every intervention
    # in the batched archive. The examiner runs after the new baseline.
    source=ref/(key+"_both.npz")
    receipt=read(ref/(key+".json"))
    assert read(ref/"result.json")["panels"][key]==digest(ref/(key+".json"))
    assert receipt["modes"]["both"]["trace"]==digest(source)
    assert receipt["exposure"]==exposure and receipt["shared"]==digest_array(x)
    with np.load(source,allow_pickle=False) as old:
        assert set(old.files)==set(trace)
        for label,observed in trace.items():
            assert np.array_equal(old[label],observed),(key,label)
    return digest(source)


def confidence(y):
    # All positions through the first predicted stop. If there is no
    # stop the whole set is included and the reply still fails.
    prob,word=y.softmax(-1).max(-1)
    end=(word==26).long()
    valid=(end.cumsum(1)-end)==0
    return dict(confidence=prob.numpy().astype("<f4"),used=valid.numpy().astype("u1"))


@torch.no_grad()
def run(root,f,i):
    tests=folder(root,f,i)
    out=tests/"check"
    out.mkdir(exist_ok=True)
    reader,bank,net,settings=open_body(root,f,i)
    assert read(tests/"settings.json")==settings
    actors={"frozen":net}
    weights={"frozen":settings["origin"]}
    for kind in MODES:
        actors[kind],rec=deploy(net,tests,kind,settings)
        weights[kind]=rec["weights"]
    source=prior(root,f,i)/"check"
    _,panels,lock=freeze()
    assert stamp(lock)==SEAL
    cfg=config(settings,weights)
    save(out/"settings.json",cfg)
    summaries={}
    for key in DECKS:
        report=out/(key+".json")
        if report.is_file():
            data=read(report)
            assert data["configuration"]==signature(cfg) and data["key"]==key
            for mode in SPEAKERS:
                assert data["records"][mode]["proof"]==digest(out/(key+"_"+mode+".npz"))
            summaries[key]=digest(report)
            continue
        t=time.monotonic()
        rows=panels[key]
        layout=MAP.get(key,key)
        x,proof=stimuli(reader,bank,layout,rows)
        grouped=layout in EPISODES
        peak=prefixes(x,grouped)
        records={}
        original=""
        for name,unit in actors.items():
            views,trace,actual=matrix(unit,x,grouped)
            proposal,spelling,end,parts=actual
            # Query changes must never change gates, stored words or the
            # probabilities of an offered action in any tested condition.
            if name=="frozen":
                if key in ORIGINAL:
                    original=baseline(trace,proof,source,key,x)
                frozen=(trace["action"],proposal,end)
            assert np.array_equal(trace["action"],frozen[0])
            assert torch.equal(proposal,frozen[1]) and torch.equal(end,frozen[2])
            extra=confidence(spelling)
            # The serial path restores an actual recurrent state before a
            # fresh question. It can see only its own state and pixels.
            meta=row_replay(reader,bank,unit,layout,rows,actual)
            assert digest_array(vector(unit))==weights[name]
            file=out/(key+"_"+name+".npz")
            write_trace(file,{**trace,**extra})
            records[name]=dict(**meta,proof=digest(file),steps=list(views))
        save(report,dict(key=key,layout=layout,configuration=signature(cfg),seconds=time.monotonic()-t,
             prior=original,records=records,render=proof,shared=digest_array(x),difference=peak))
        summaries[key]=digest(report)
        print(f,i,key,round(time.monotonic()-t,1),max(x["batch_changes"] for x in records.values()),flush=True)
    save(out/"result.json",dict(setup=signature(cfg),panels=summaries))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=BODIES)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    args=cli.parse_args()
    run(args.root,args.family,args.seed)
