"""R3SWITCH. How much of an operation does the final pointer reveal?"""
from pathlib import Path
import sys
import torch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from switch_cell import CODE,ARMS,OUT
from switch_world import group,REPEATS
from mep_exam import load
from canvas_report import write


def unpack(s,shape):
    assert s.startswith("x") and set(s[1:])<=set("01234567")
    return torch.from_numpy((np.frombuffer(s[1:].encode(),np.uint8)-48).astype(int)).view(*shape)


def audit():
    torch.set_num_threads(1)
    items=[]
    for seed in (1,2,3):
        for n in (1,2):
            deck=group(seed,n,"cpu")
            for f in "CG":
                tag=f+"PE"+str(seed)
                fit=load(OUT/CODE/(tag+"_fit.json"))
                ref=load(OUT/"R3XR"/(tag+"_fit.json"))
                assert fit["visits"]==REPEATS and fit["tag"]==tag==ref["tag"]
                assert fit["body"]==ref["body"] and fit["original"]==ref["model"]
                packet=fit["examples"][n-1]
                assert deck["proof"]==packet["practice"]
                assert len(packet["snapshots"])==(len(deck["target"])+95)//96
                obs=unpack(packet["actions"],packet["shape"])
                y=unpack(packet["target"],deck["target"].shape)
                choice=unpack(packet["selected"],(-1,))
                truth=unpack(packet["labels"],(-1,))
                assert torch.equal(y,deck["target"]) and torch.equal(truth,deck["truth"])
                assert torch.equal(choice,deck["chosen"])
                start=3*int(n==2)
                examples=len(deck["rows"])*REPEATS
                assert tuple(obs.shape)==(examples,3 if n==1 else 5,n)
                assert int(obs.max())<=3
                ok=obs.eq(y[:,None]).all(-1)
                single=ok.sum(-1).eq(1)
                winner=ok[torch.arange(examples),truth-start]
                picked=ok[torch.arange(examples),choice-start]
                for arm,v in fit["fits"].items():
                    assert arm in ARMS[1:] and v["contacts"]==8608
                    count=(round(examples*int(arm[1:])/100) if arm.startswith("l") else examples)
                    assert v["events"][n-1]==count and v["rows"][n-1]<=len(deck["rows"])
                correct=(single&winner)
                for j,(role,idx,name) in enumerate(deck["rows"]):
                    sl=slice(j*REPEATS,(j+1)*REPEATS)
                    items.append(dict(model=f,seed=seed,arity=n,role=role,form=idx,
                              unique_right=int(correct[sl].sum()),ambiguous=int((ok.sum(1)[sl]>1).sum()),
                              impossible=int((ok.sum(1)[sl]==0).sum()),sampled_right=int(picked[sl].sum()),
                              l1=int((deck["order"][sl]<examples//100).sum()),
                              l10=int((deck["order"][sl]<examples//10).sum()),count=REPEATS))
                print(tag,n,int(correct.sum()),"unique right of",len(correct),flush=True)
            del deck
    write(OUT/CODE/"practice.csv",items)


if __name__=="__main__":
    audit()
