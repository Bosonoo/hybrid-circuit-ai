"""Compare the loss-side word positions and what can be seen before fitting."""
from pathlib import Path
import json
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import store,signature,digest
from quarters_cases import alphabet
from weft_cell import N,H,WIDTH,P,C,alphabet_taps,patches
from weftr_train import load_data,B,BATCH


def audit(root,seed):
    torch.set_num_threads(1)
    info,d=load_data(root,seed)
    codec=alphabet(root)
    shape,code=alphabet_taps(codec)
    source=torch.cat([torch.zeros(len(code),2*H),shape,code],-1)
    ix=d["pos"][:,:,:,:-1]
    exposure=d["x"].gather(2,ix.flatten(2)).reshape_as(ix)
    labels=d["pairs"].bool()
    expected=code[d["target"]].flatten(-2)
    eligible=correct=n=0
    bad=0
    longest=0
    for i in range(0,len(labels),8):
        block=exposure[i:i+8]
        truth=expected[i:i+8]
        y=labels[i:i+8]
        start,length,word=patches(source[block.flatten(0,2)],code[3])
        start=start.view_as(y)
        eligible+=int((start&y).sum())
        n+=int(y.sum())
        match=word.reshape(*y.shape,P*C).eq(truth[:,:,None,None]).all(-1)
        known=(match&start).flatten(2).any(-1)
        correct+=int(known[:,:BATCH].sum())
        bad+=int((y&~start).sum())
        longest=max(longest,int(length.view_as(y)[y].max()))
    row=dict(seed=seed,cases=info["truths"],audit=digest(Path(__file__)),data=signature(info),
             marks=n,eligible=eligible,missed=bad,codable=correct,longest=longest)
    print(seed,eligible,n,bad,correct,info["truths"],longest,flush=True)
    path=root/("v2weftrdata"+str(seed))/"audit.json"
    if path.exists():
        assert json.loads(path.read_bytes())==row
    else:
        store(path,row)


if __name__=="__main__":
    for i in (1,2,3):
        audit(Path(sys.argv[1]),i)
