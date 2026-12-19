"""Independent first-reply sample from the lexical port. No physical access."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import sys
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_reply import Reader
from book_train import assign,make,setup,digest,store
from galley_run import state_distance,replay
from keyway_run import source
from ribbon_port import SheetAlphabet,initialize,choose,TEMP,SAMPLE
from ribbon_cases import SECTIONS,FAMILIES,questions,grade,stamp,limit


def speaker(root,tag):
    p,=root.glob("v2workspace*/"+tag+".f32")
    receipt=json.loads(p.with_suffix(".json").read_bytes())
    cfg=receipt["plan"]["config"]
    last=receipt["progress"][-1]
    assert cfg["seed"]==int(tag[-1]) and last["kind"]=="finished"
    assert last["sha256"]==digest(p)
    setup("cpu",cfg["seed"])
    net=make(cfg["kind"],cfg["size"],False)
    assign(p,net)
    net.eval().requires_grad_(False)
    assert sum(v.numel() for v in net.parameters())==cfg["count"]
    alphabet=root/"v2books/edition1/alphabet.json"
    assert digest(alphabet)==cfg["alphabet"]
    reader=Reader(alphabet,net,cfg["seed"])
    port=SheetAlphabet(alphabet)
    port.audit(reader)
    return reader,port,dict(model=tag,seed=cfg["seed"],size=cfg["size"],kind=cfg["kind"],
                           count=cfg["count"],sha256=last["sha256"],updates=last["through"],
                           alphabet=cfg["alphabet"],available=int(port.mask.sum()))


def reply(reader,line,live,allowed,n):
    state,rng=live
    query=([0] if state is None else [])+[1,*reader.tokens(line),3,2]
    if state is None:
        x,state=reader.net(torch.tensor([query]))
    else:
        for code in query:
            x,state=reader.net(torch.tensor([[code]]),state)
    pieces=[]
    final="limit"
    for _ in range(n):
        key,rng=choose(x[0,-1],rng,allowed)
        if key<8 and key!=3:
            final="control"
            break
        x,state=reader.net(torch.tensor([[key]]),state)
        if key==3:
            final="end"
            break
        pieces.append(key)
    return pieces,reader.decode(pieces),final,(state,rng)


def examine(reader,port,folder,proof,topic,branch,use_mask):
    rng=initialize(proof["seed"])
    live=(None,rng)
    started=time.monotonic()
    private=[]
    info=[]
    mask=port.mask if use_mask else None
    for j,q in enumerate(questions(topic,branch)):
        n,_=limit(branch,j)
        ids,text,end,new=reply(reader,q,live,mask,n)
        record=grade(topic,branch,j,text,end)
        available=sum(not bool(port.mask[k]) for k in ids)
        state_ok=False
        if branch=="long" and j==1:
            a,b,c,again=reply(reader,q,replay(live),mask,n)
            state_ok=a==ids and b==text and c==end and state_distance(new[0],again[0])==0 and torch.equal(new[1],again[1])
            assert state_ok
        info.append(dict(turn=j,**record,n=len(ids),bad=available,end=end,restored=state_ok))
        private.append(dict(ids=ids,text=text))
        live=new
    raw=json.dumps(private,ensure_ascii=True,separators=(",",":")).encode()
    base=("desk" if use_mask else "raw")+str(topic)+branch
    doc=dict(config=proof,topic=topic,branch=branch,mask=bool(use_mask),rows=info,
             sha256=sha256(raw).hexdigest(),seconds=time.monotonic()-started)
    p=folder/(base+".private")
    if p.exists():
        assert p.read_bytes()==raw
    else:
        with p.open("xb") as fil:
            fil.write(raw)
    store(folder/(base+".json"),doc)
    first=info[0]
    print(proof["model"],base,first["end"],first["words"],first["early"],first["late"],
          first["bad"],first["answered"],round(doc["seconds"],2),flush=True)


@torch.inference_mode()
def trial(root,arm,i,order):
    reader,port,proof=speaker(root,arm+str(i))
    folder=root/("v2ribbondirect"+arm+str(i))
    proof.update(temperature=TEMP,random=SAMPLE,packet=stamp(),driver=source("ribbon_direct"),
                 port=source("ribbon_port"),cases=source("ribbon_cases"))
    folder.mkdir(exist_ok=True)
    p=folder/"settings.json"
    if p.exists():
        assert json.loads(p.read_bytes())==proof
    else:
        store(p,proof)
    for name in order:
        for topic in (0,1):
            for branch in SECTIONS:
                file=folder/(name+str(topic)+branch+".json")
                if file.exists():
                    doc=json.loads(file.read_bytes())
                    assert doc["config"]==proof and digest(file.with_suffix(".private"))==doc["sha256"]
                else:
                    examine(reader,port,folder,proof,topic,branch,name=="desk")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=FAMILIES)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("--modes",nargs="+",choices=("desk","raw"),default=("desk","raw"))
    a=cli.parse_args()
    trial(a.root,a.arm,a.seed,a.modes)
