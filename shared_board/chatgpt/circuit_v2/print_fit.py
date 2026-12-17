"""V2PRINT. Calibrate only the current 128-input optical conductances.

The renderer keeps all fonts. The deployed circuit has neither atlas nor
string table. Augment only practice masks, never a target font.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F

import assembly
import checkpoint as ck
from decouple import Sampled
from focus import savefit
import keyworld
from page import normal,VOCAB
from page_fit import marks,symbols
from paper_window import Pad
import read_reply


class Adapted(Sampled):
    pass


def distort(original,seed=7500041,count=256):
    assert original.shape==(2,66,16,8)
    gen=torch.Generator(device="cpu").manual_seed(seed)
    y,x=torch.meshgrid(torch.arange(16.),torch.arange(8.),indexing="ij")
    grid=torch.stack((x-3.5,y-11.5),-1)
    draws=torch.rand(count,4,generator=gen)
    scale=.78+.3*draws[:,None,None,:2]
    shift=1.5*draws[:,None,None,2:]-.75
    power=torch.tensor([.72,1.,1.36])[torch.randint(3,(count,1,1,1),generator=gen)]
    points=(grid-shift)/scale
    points=(points+torch.tensor([0.,4.]))/torch.tensor([4.,8.])
    y=F.grid_sample(original.reshape(1,-1,16,8).expand(count,-1,-1,-1),points,
                    mode="bilinear",padding_mode="zeros",align_corners=False)
    y=y.clamp_min(0.).pow(power)
    return torch.cat((y.reshape(2*count,66,16,8),original.repeat(16,1,1,1)),0)


def optical(images):
    x=images.flatten(-2)
    x=x/x.amax(-1,keepdim=True).clamp_min(.025)
    return normal(x)


@torch.no_grad()
def fit(net,original):
    x=optical(distort(original)).flatten(0,1).double()
    a=torch.cat((x,torch.ones_like(x[:,:1])),1)
    target=torch.eye(66,dtype=a.dtype).repeat(len(a)//66,1)
    beta=torch.linalg.solve(a.T @ a+.01*torch.eye(a.shape[1]),a.T @ target)
    net.reader.weight.copy_(beta[:-1].T)
    net.reader.bias.copy_(beta[-1])
    return dict(glyphs=len(a),ridge=.01,styles=[0,1],learned=beta.numel(),displays=256)


@torch.no_grad()
def analytic(net,masks):
    x=masks.flatten(2)
    x=x/x.amax(-1,keepdim=True).clamp_min(.025)
    s=net.read(x)
    choices=s.argmax(-1)
    letters=list(symbols())+["<stop>"]
    used=set("".join(w for words,_ in read_reply.conversation() for w in words))
    used.add("<stop>")
    out=[]
    for j,row in enumerate(choices.tolist()):
        misses=[(letters[i],letters[p]) for i,p in enumerate(row) if p!=i]
        out.append(dict(style=j,n=len(row),correct=len(row)-len(misses),
               alphabet=len(used),prompt_errors=sum(w in used for w,p in misses),errors=misses))
    return out


def calibrate(args,cls=Adapted,stage="rehearse_print",fit_fn=fit,parent=Sampled):
    prior,d=assembly.load(args.checkpoint,"cpu")
    assert type(prior) is parent
    net=cls(prior.core.seed)
    diff=net.load_state_dict(prior.state_dict(),strict=False)
    assert not diff.unexpected_keys and set(diff.missing_keys)==set(getattr(net,"additional",()))
    net.core.refresh()
    net.eval()
    deck=keyworld.Deck("cpu")
    a=marks(deck)
    training=a[:2].clone().contiguous()
    stats=fit_fn(net,training)
    # Only inspect the transfer styles after fitting.
    baseline=analytic(prior,a)
    candidate=analytic(net,a)
    out=ck.private(args.name)
    out.mkdir(exist_ok=False)
    stats["hits"]=[r["correct"] for r in candidate[:2]]
    saved=savefit(net,d,out,args.checkpoint,stage,stats)
    assert analytic(saved,a)==candidate
    ck.record(out/"optics.json",dict(seed=net.core.seed,stage=stage,baseline=baseline,candidate=candidate,
                                      training=[0,1],atlas=deck.info["sha256"]))
    for k,rows in (("before",baseline),("after",candidate)):
        print(k,[(r["correct"],r["prompt_errors"]) for r in rows],flush=True)


def evaluate(args):
    net,d=assembly.load(args.checkpoint,args.device)
    root=ck.private(args.name)
    root.mkdir(exist_ok=False)
    pad=Pad(args.device)
    ck.record(root/"settings.json",dict(seed=net.core.seed,device=args.device,sources=ck.source(),
            checkpoint=args.checkpoint,origins=args.origins,styles=args.styles,os_input=False))
    original=pad.atlas.clone()
    glyphs=pad.glyphs.clone()
    loop=None
    # The simulator selects the font for this panel. The policy sees its
    # actual pixels and never knows the render flag or style number.
    for style in args.styles:
        pad.glyphs[:2].copy_(glyphs[style].expand_as(pad.glyphs[:2]))
        pad.atlas[:2].copy_(original[style].expand_as(pad.atlas[:2]))
        for o in args.origins:
            loop=read_reply.evaluate(net,pad,o,f"print{style}",root,loop=loop)


def cli():
    c=argparse.ArgumentParser()
    c.add_argument("verb",choices=("fit","evaluate"))
    c.add_argument("--checkpoint",required=True)
    c.add_argument("--name",required=True)
    c.add_argument("--device",default="cuda")
    c.add_argument("--origins",nargs="+",type=int,default=(7660031,7790031))
    c.add_argument("--styles",nargs="+",type=int,choices=range(6),default=tuple(range(6)))
    return c.parse_args()


if __name__=="__main__":
    args=cli()
    if args.verb=="fit":
        calibrate(args)
    else:
        evaluate(args)
