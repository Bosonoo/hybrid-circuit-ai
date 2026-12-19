"""Check the new PROP names, marked positions, neutral outputs and dry loss."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent))

from book_stream import Edition,digest,CODE,ANSWER
from book_pack import ALPHABET
from book_spine import extra,Labels,active,MARK
from book_cell import make,count
from book_glint import transplant
from book_train import assign
from overlap_text import HOME,GROUPS,ROOT
from vocabulary_audit import occurrences
from prop_cases import SCENES,stamp,cases
import report
import torch


def names():
    assert stamp()=="6f7b67cde9973a207061886aa4af6430cc2fd346b39d5b7b41d78e8fc655dd5d"
    for a,b in zip(cases(0),cases(1),strict=True):
        assert a["request"].replace(a["item"],b["item"])==b["request"]
    for name in ("chat","fiction","salon","fables","situations"):
        hits=[0]*len(SCENES)
        for i in range(GROUPS[name]):
            group=f"{name}_{i:03d}"
            manifest=json.loads((HOME/group/"manifest.json").read_bytes())
            assert manifest["alphabet"]==ALPHABET and digest(ROOT/(group+".u16"))==manifest["input"]
            raw=(HOME/group/"words").read_bytes()
            assert sha256(raw).hexdigest()==manifest["files"]["words"]
            raw=b" "+raw
            for k,(word,*_) in enumerate(SCENES):
                hits[k]+=occurrences(raw,word)
        print(name,hits,flush=True)
        if any(hits):
            raise ValueError("look for prior exposure")


@torch.no_grad()
def verify(seed):
    d=Edition(ROOT,"cpu",seed,(3,3,3),weave=True,lantern=True)
    a=SimpleNamespace(lantern=True,kind="glint",length=256,copies=1,parts="3,3,3",data=ROOT)
    tags=Labels(a,d,ROOT.parent/"spine"/"marks.bin")
    row,_=d.brief_batch(0,256)
    mask=tags.batch(0,256)
    assert ((row[:,1:][mask]&ANSWER)!=0).all()
    for (blob,offset),(bits,_,) in zip(d.series,tags.rows,strict=True):
        assert not (bits&((blob&CODE)<8)).any()
    print(seed,d.mark,MARK,sum(int(b.sum()) for b,_ in tags.rows),flush=True)
    run="marathonwide"+str(seed)
    params,=report.DATA.glob("v2workspace*/"+run+".f32")
    plan=json.loads(params.with_suffix(".json").read_bytes())
    assert digest(params)==plan["progress"][-1]["sha256"]
    parent=make("rail","medium",False)
    assign(params,parent)
    net=make("glint","medium",False)
    transplant(net,parent)
    stream,targets=(row[:,:-1]&CODE).long(),row[:,1:]
    y=parent(stream)[0]
    out,_,current=net.observe(stream)
    assert torch.equal(y,out) and torch.equal(net(stream)[0],out)
    for mode in ("fleck","spine"):
        loss=extra(mode,net,out,current,targets,mask)
        assert torch.isfinite(loss) and loss>0
        print(run,mode,count(net),int(mask.sum()),int(active(targets,mask).sum()),float(loss),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.manual_seed(325)
    names()
    for i in (1,2,3):
        verify(i)
