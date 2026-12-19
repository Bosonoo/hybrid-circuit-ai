"""Audit the private LANTERN split and verify clean transfer of MARATHON."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from book_stream import Edition,CODE,digest
from book_cell import make,count
import book_cadenza
import book_glint
from book_train import assign
from book_lantern import ROOT,RARE,Tokenizer,OMIT,key
from vellum_cases import excluded
from fireside_run import check_record


def clean(data):
    banned={key(v) for v in OMIT}
    names,others=excluded()
    banned.update(key(v) for v in others)
    codec=Tokenizer.from_file(str(ROOT/"alphabet.json"))
    for name,(a,_) in zip(("salon","fables","situations"),data.series,strict=True):
        contacts=(a.cpu().numpy()&CODE).astype(np.int32)
        # Visit boundaries cannot spell a name. Decode side by side after
        # mapping those controls to their exact turn boundaries.
        cues=np.flatnonzero(contacts==1)
        stops=np.flatnonzero(contacts==3)
        stop=stops[np.searchsorted(stops,cues)]
        observed=0
        for start in range(0,len(cues),512):
            ids=[(contacts[c+1:d]-8).tolist() for c,d in zip(cues[start:start+512],stop[start:start+512],strict=True)]
            for prompt in codec.decode_batch(ids):
                if key(prompt) in banned:
                    raise ValueError("held instruction")
                observed+=1
        pos=np.flatnonzero(contacts<4)
        rare=0
        for start in range(0,len(pos)-1,1024):
            ids=[(contacts[c+1:d]-8).tolist() for c,d in zip(
                pos[start:start+1024],pos[start+1:start+1025])]
            for text in codec.decode_batch(ids):
                rare+=int(bool(RARE.search(text)))
        if name!="salon" and rare:
            raise ValueError("held name")
        print(name,int((contacts==0).sum()),observed,rare,flush=True)


def provenance():
    from book_storybank import scenes
    from book_shelves import SHELVES,chapters
    held={x["author"] for x in chapters(SHELVES,True)}
    authors=set()
    seen=set()
    for s in scenes():
        assert s["author"] not in held and s["mark"] not in seen
        seen.add(s["mark"])
        authors.add(s["author"])
    print("extra scenes, credited author hashes",len(seen),len(authors))


@torch.inference_mode()
def transfer(parent):
    model=make("rail","medium",False)
    if parent:
        f,=report.DATA.glob("v2workspace*/"+parent+".f32")
        assert json.loads(f.with_suffix(".json").read_text())["progress"][-1]["sha256"]==digest(f)
        assign(f,model)
    x=torch.randint(8,4096,(4,96))
    x[:,:2]=torch.tensor([0,1])
    x[:,45:47]=torch.tensor([3,2])
    y,z=model(x)
    for k in ("cadenza","haze","glint"):
        net=make(k,"medium",False)
        (book_glint if k!="cadenza" else book_cadenza).transplant(net,model)
        score,state=net(x)
        assert torch.equal(score,y) and check_record(state[:model.depth],z)==0
        print(parent or "neutral",k,count(net),sum(u.numel() for t in net.initial(1) for u in t),
              "exact",len(y.flatten()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--parents",nargs="*",default=[])
    p.add_argument("--data",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(37)
    if args.data:
        e=Edition(ROOT,"cpu",1,(3,3,3),weave=True,lantern=True)
        print(e.mark,e.shares,flush=True)
        clean(e)
        provenance()
    for parent in args.parents or [""]:
        transfer(parent)
