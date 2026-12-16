"""R3Y. Same facts, same question, different focus. Native free continuations."""
import argparse
import json
from pathlib import Path
import random
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from topic_cases import TWIN,SALTS,twins,panels,signature
from topic_session import converse,build,Player,weights,TOPIC
from topic_train import CODE,save,OUT,checksum,restore,STEPS,LENGTH,BATCH,case
from long_visit import visit,PEOPLE
from route_eval import Lines
from timed_test import verify as verify_base


def verify_fit(seed,code=CODE,updates=STEPS):
    verify_base(seed)
    rows=[]
    for f in "CG":
        tag=f+str(seed)
        item=json.loads((OUT/code/(tag+"_input.json")).read_text())
        assert item["tag"]==tag and item["steps"]==updates and item["batch"]==BATCH
        assert item["history"]==LENGTH and item["curve"][-1]["at"]==updates
        assert item["initial"]!=item["final"]
        rows.append(item)
    assert rows[0]["practice"]==rows[1]["practice"]
    assert abs(rows[0]["parameters"]/rows[1]["parameters"]-1)<.01


@torch.inference_mode()
def check(device,factory=build):
    # Restrict the replay test to practice words and phrases, without
    # inspecting a held answer or using any score for model selection.
    rnd=random.Random(27487)
    panel=[]
    for i in range(5):
        lines=[x[0] for x in case(rnd)]+["Hello.","Thank you."]
        panel.append([(s,"","empty",0) for s in lines])
    for raw in (True,False):
        model=factory("C1",device,raw)
        p=Player(model,len(panel))
        for cuts in ([],[3]):
            first,_=converse(p,panel,boundaries=cuts,details=True)
            stim=[[(a,"","empty",0) for a in lines] for lines in first["inputs"]]
            if raw:
                assert stim==panel
            earlier=Player(build("C1",device,True),len(panel))
            captures=[]
            route=Lines(stim)
            second=visit(earlier,stim,hook=route,boundaries=cuts,
                         collect=lambda a,b:captures.extend([a,b]))
            assert first["beats"]==second["beats"]
            assert first["sentences"]==captures[0] and first["limits"]==captures[1]
            assert route.codes==first["choices"]
        print("all replayed characters agree",raw,flush=True)


@torch.inference_mode()
def evaluate(seed,dev,code=CODE,factory=build,groups=panels,make_twins=twins,
             salts=SALTS,paired=TWIN,updates=STEPS):
    verify_fit(seed,code,updates)
    parent=weights(seed)
    ordinary=groups()
    worlds={f"{salt}_{k}":make_twins(salt,k) for salt in paired for k in ("title","lower","invented")}
    cases={k:signature(v) for k,v in {**ordinary,**worlds}.items()}
    dest=OUT/code/f"test_{seed}.json"
    if dest.exists():
        payload=json.loads(dest.read_text())
        assert payload["proof"]==cases and payload["seed"]==seed
    else:
        payload=dict(seed=seed,salts=salts,twin=paired,proof=cases)
    for f in "CG":
        for raw in (True,False):
            tag=f+str(seed)
            arm=f+("T" if raw else "Y")
            model=factory(tag,dev,raw,parent)
            result=payload.setdefault(arm,dict(router=checksum(model.router),
                 ear="" if raw else checksum(model.ear),blind={},paired={}))
            assert result["router"]==checksum(model.router)
            assert result["ear"]==("" if raw else checksum(model.ear))
            p=Player(model,64)
            for k,story in ordinary.items():
                if k in result["blind"]:
                    continue
                data,_=converse(p,story,boundaries=[6] if k=="two" else [],details=True)
                result["blind"][k]=data
                save(dest,payload)
                print(seed,arm,k,flush=True)
            del p
            q=Player(model,128)
            for key,group in worlds.items():
                if key in result["paired"]:
                    continue
                base,charge=converse(q,group,take=None if raw else 6,details=True)
                entry=dict(base=base)
                if not raw:
                    # Same intervention in all three challenges. Measure the
                    # first following answer. The other outcomes remain stored.
                    altered,_=converse(q,group,take=6,source=charge.roll(64,0),details=True)
                    for names in ("inputs","sentences","limits","choices"):
                        assert [v[:6] for v in base[names]]==[v[:6] for v in altered[names]]
                    entry.update(cross=altered,difference=float((charge[:64]-charge[64:]).abs().mean()))
                result["paired"][key]=entry
                save(dest,payload)
                print(seed,arm,key,flush=True)
            del q


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--check",action="store_true")
    cli.add_argument("--seed",nargs="+",type=int)
    op=cli.parse_args()
    torch.set_num_threads(1)
    if op.check:
        check(op.device)
    for s in op.seed or []:
        evaluate(s,op.device)
