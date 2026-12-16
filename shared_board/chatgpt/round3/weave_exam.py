"""R3FOLIOR. Same practice, new choice histories and isolated address controls."""
import argparse
from pathlib import Path
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from weave_cell import Weave,CODE,TAGS
from folio_cell import CODE as OLD
from folio_exam import (trained as previous,panel,collect,checksum,Cases,STYLES,
                        read,save,OUT,HOME,task_width)

SALTS=(295967,975493)


def trained(tag,dev="cpu"):
    model=Weave(tag[:2])
    model.load_state_dict(torch.load(HOME/CODE/(tag+".pt"),map_location="cpu",weights_only=True))
    doc=read(OUT/CODE/(tag+"_fit.json"))
    assert doc["model"]==checksum(model) and doc["tag"]==tag
    assert doc["conduct"]["incidence"]==model.axis.argmax(0).tolist()
    return model.eval().requires_grad_(False).to(dev)


def interventions(m,old,w,dev):
    code,hit,photos=(x.to(dev) for x in w.tape.batch[:3])
    symbols=m.encode_photos(photos)
    assert torch.equal(old.lens,m.lens)
    before=old.parse(code,hit,symbols)
    now=m.parse(code,hit,symbols)
    width=task_width(w.style)
    result={}
    def try_it(key,fit,vector):
        result[key]=collect(fit,vector,symbols,hit,width,"ordinary")[0]
    try_it("key_only",old,before._replace(place=now.place))
    try_it("old_key",m,now._replace(place=before.place))
    for bank in (0,1):
        place=now.place.unflatten(-1,(8,8))
        collapse=place.sum(-1-bank)
        folded=torch.nn.functional.pad(collapse,(0,56))
        try_it("remove"+str(bank),m,now._replace(place=folded))
    return result


@torch.inference_mode()
def run(tag,dev,decks):
    t=int(time.time())
    m=trained(tag,dev)
    ref=tag[0]+"P"+tag[-1]
    old=previous(ref,dev)
    result=dict(tag=tag,model=checksum(m),reference=ref,original=checksum(old),start=t,panels={})
    for (s,k),w in decks.items():
        result["panels"][f"{s}_{k}"]=dict(new=panel(m,w,dev),old=panel(old,w,dev),
                                           controls=interventions(m,old,w,dev))
    result["end"]=int(time.time())
    save(OUT/CODE/(tag+"_test.json"),result)
    print(tag,len(decks),result["end"]-t,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cpu")
    cli.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    args=cli.parse_args()
    decks={(s,k):Cases(s,k) for s in SALTS for k in STYLES}
    for tag in args.jobs:
        run(tag,args.device,decks)
