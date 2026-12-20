"""Physical replies on the original and independently locked handover decks."""
from pathlib import Path
import json
import sys
import time

import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tableau_run import capture,controls,answer,mark,historical,outcome
from tableau_world import VARIANTS,atlas,stamp
from tableaur_train import key,panels,SETS,decks,verified,args,save
from tableaur_cell import Reader


@torch.inference_mode()
def run(root,form,seed,version):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model,fit=verified(root,form,seed,version)
    actor=Reader(root,form,seed,True,model)
    bank,sh=atlas(root)
    assert sh==fit["alphabet"] and actor.proof["sight"]==fit["lens"]
    tag=key(form,seed,version)
    folder=root/("v2tableaur"+tag)
    historic=historical(actor,form,seed,root)
    first=time.monotonic()
    summary=[]
    for which in SETS:
        output_folder=folder/which
        output_folder.mkdir(exist_ok=True)
        for d in panels(which):
            vname=d["condition"]+str(d["group"])
            receipt=output_folder/(vname+".json")
            if receipt.exists():
                record=json.loads(receipt.read_bytes())
                assert record["fit"]==fit["sha256"] and stamp(d)==record["scene"]
                summary.append(record["passed"])
                continue
            saved={v:capture(actor,bank,d,v) for v in VARIANTS}
            takes=[s[1] for s in saved.values()]
            assert takes[0]["end"]==takes[1]["end"] and takes[0]["start"]==takes[2]["start"]
            assert takes[0]["start"]!=takes[1]["start"] and takes[0]["end"]!=takes[2]["end"]
            tests=[]
            phys=[]
            traces={}
            for v,(s,_,_,actions) in saved.items():
                tests+=controls(actor,saved,bank,d,v)
                traces[v]=actions
                for q in range(5):
                    result,tape=answer(actor,bank,d,v,q,s)
                    traces[v+str(q)]=tape
                    phys.append(result)
            assert all(len({a["input"] for a in phys if a["role"]==q})==1 for q in range(5))
            output=output_folder/(vname+".npz")
            if not output.exists():
                with output.open("xb") as f:
                    np.savez_compressed(f,**traces)
            else:
                with np.load(output,allow_pickle=False) as check:
                    assert set(check.files)==set(traces)
                    assert all(np.array_equal(check[k],a) for k,a in traces.items())
            ok=outcome(takes,phys)
            summary.append(ok)
            doc=dict(fit=fit["sha256"],arm=tag,scene=stamp(d),takes=takes,tests=tests,
                     trials=phys,passed=ok,trace=mark(output.read_bytes()),
                     duration=time.monotonic()-first,program=mark(Path(__file__).read_bytes()))
            save(receipt,doc)
            print(tag,which,vname,sum(i["guessed"] for i in phys),sum(i["delivered"] for i in phys),
                  sum(i["passed"] for i in phys),ok,round(doc["duration"],2),flush=True)
    save(folder/"scores.json",dict(arm=tag,weights=fit["sha256"],earlier=historic,
         hand=actor.proof,program=mark(Path(__file__).read_bytes()),answers=summary,
         groups=decks(),run_code=mark(Path(__file__).with_name("tableau_run.py").read_bytes())))


if __name__=="__main__":
    run(*args())
