"""R3FOLIO. Serial evaluation with no raw history or query-time retrieval."""
import argparse
from pathlib import Path
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from folio_cell import Folio,Potentials,Batch,CODE,TAGS
from folio_words import SILENT
from folio_world import Cases,N,PAIRS,STYLES,SALTS,LAWS,task_width
from gesture_train import OUT,HOME,checksum
from canvas_report import read
from canvas_exam import save
from glyph_words import digest


def trained(tag,dev):
    model=Folio(tag[:2])
    model.load_state_dict(torch.load(HOME/CODE/(tag+".pt"),map_location="cpu",weights_only=True))
    doc=read(OUT/CODE/(tag+"_fit.json"))
    assert doc["model"]==checksum(model) and doc["tag"]==tag
    return model.eval().requires_grad_(False).to(dev)


def decode(scores,ask):
    return torch.where(ask>=.5,scores.argmax(-1),SILENT)


def codes(t):
    return ["".join(map(str,row)) for row in t.tolist()]


def collect(model,pulse,symbols,hit,width,law):
    p=pulse
    if law=="all":
        p=p._replace(write=hit.ne(0).any(-1).float())
    if law=="winner":
        p=p._replace(place=torch.nn.functional.one_hot(p.place.argmax(-1),64).float())
    answer=[]
    state=model.start(len(hit))
    for i in range(hit.shape[1]):
        step=Potentials(*(part[:,i:i+1] for part in p))
        if i==hit.shape[1]-width:
            # All remaining turns are read-only questions without a picture word.
            assert not hit[:,i:].any()
            if law=="cut":
                state.zero_()
            if law=="exchange":
                state=state.roll(PAIRS,0)
            if law=="permute":
                symbols=symbols.roll(1,1)
        past=state
        state,out=model.stream(state,step,symbols)
        if law=="echo":
            # Twenty identical samples of a held drive within an utterance.
            a=step.place*step.write[...,None]
            n=1.-(1.-a).pow(20)
            state=torch.lerp(past,step.value,n.transpose(1,2))
        answer.append(decode(out,step.ask))
    assert state.isfinite().all() and state.abs().max()<=1.001
    return codes(torch.cat(answer,1)),digest(state)


def panel(model,w,dev):
    items=w.tape.batch
    code,hit,photos=(x.to(dev) for x in items[:3])
    symbols=model.encode_photos(photos)
    pulse=model.parse(code,hit,symbols)
    data={}
    final={}
    for law in LAWS:
        data[law],final[law]=collect(model,pulse,symbols,hit,task_width(w.style),law)
    # Numerical probes are observations of actual activations, not targets.
    k=pulse.place
    last=k[:,-task_width(w.style):]
    overlap=last @ last.transpose(-1,-2)
    peak=k.amax(-1).mean().item()
    write=(pulse.write*10000).round().long()
    ids=k.argmax(-1)
    zero=torch.eye(len(last[0]),device=dev)
    rival=(overlap*(1.-zero)).amax((1,2))
    return dict(proof=w.stamp,reply=data,final=final,peak=peak,rival=rival.tolist(),
                write=write.tolist(),address=ids.tolist())


@torch.inference_mode()
def run(tag,dev,decks):
    t=int(time.time())
    m=trained(tag,dev)
    panels={f"{s}_{k}":panel(m,w,dev) for (s,k),w in decks.items()}
    out=dict(tag=tag,model=checksum(m),start=t,end=int(time.time()),panels=panels)
    save(OUT/CODE/(tag+"_test.json"),out)
    print(tag,len(panels),out["end"]-t,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cpu")
    cli.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    args=cli.parse_args()
    decks={(s,k):Cases(s,k) for s in SALTS for k in STYLES}
    for tag in args.jobs:
        run(tag,args.device,decks)
