"""Learn static visual, feedback and reciprocal conductances from paired symbols.

No question, answer or scene in this calibration. This is a very strong
isolated-letter teacher and a known aligned monospace grid.
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch

import assembly
import checkpoint as ck
import contract as io
import keyworld
import release
from focus import Bipolar,savefit
from page import Page,normal,VOCAB


def symbols():
    return release.legacy().dw.decode(list(range(VOCAB)))


def marks(deck):
    # A drawn return and a final marker are separate, printable shapes.
    a=deck.atlas
    line=a.new_zeros((16,8))
    line[5:10,6]=1.
    line[9,1:7]=1.
    line[7,3]=line[8,2]=line[10,2]=line[11,3]=1.
    stop=a.new_zeros((16,8))
    stop[4:12,1:7]=1.
    stop[5:11,2:6]=0.
    stop[7:9,3:5]=1.
    ids=torch.tensor([ord(q)-32 for q in symbols()[1:]],device=a.device)
    return torch.cat((line[None,None].expand(len(a),1,16,8),a[:,ids],
                      stop[None,None].expand(len(a),1,16,8)),1)


def fit(net,deck,styles=(0,1),alpha=.01):
    # Curriculum only. Two distinct aligned weights, each printable
    # labelled by the input rail used by the existing language cascade.
    glyph=marks(deck)[list(styles)].flatten(2)
    x=(glyph-glyph[:,:,:1]).abs()
    x=x/x.amax(2,keepdim=True).clamp_min(.025)
    u=normal(x.flatten(0,1)).double()
    u=torch.cat((u,torch.ones_like(u[:,:1])),1)
    y=torch.eye(VOCAB+1,dtype=u.dtype).repeat(len(styles),1)
    beta=torch.linalg.solve(u.T @ u+alpha*torch.eye(u.shape[1]),u.T @ y)
    means=x.mean(0)[:VOCAB]
    # A local physical key-down and modifier pair is observed together
    # with the letter which it made. No typed message is provided.
    actual=deck.teacher[torch.tensor([ord(c)-32 for c in symbols()[1:]])]
    pair=torch.zeros_like(net.receptor.weight)
    pair[torch.arange(1,VOCAB),actual[:,0]+io.K*actual[:,1]]=1.
    with torch.no_grad():
        net.reader.weight.copy_(beta[:-1].T)
        net.reader.bias.copy_(beta[-1])
        net.articulate.weight.copy_(means.T)
        net.receptor.weight.copy_(pair)
        pred=net.read(x)
        vals=pred.topk(2,dim=-1).values
        hits=(pred.argmax(-1)==torch.arange(VOCAB+1)[None,:]).sum(1)
        return dict(styles=list(styles),ridge=alpha,glyphs=len(x)*(VOCAB+1),hits=hits.tolist(),
          physical=len(actual),minimum_gap=float((vals[:,:,0]-vals[:,:,1]).min()),
          learned=sum(p.numel() for p in (net.reader.weight,net.reader.bias,
                   net.articulate.weight,net.receptor.weight)))


def make(name,checkpoint):
    parent,d=assembly.load(checkpoint,"cpu")
    if type(parent) is not Bipolar:
        raise ValueError("Visual page calibration requires signed K1R")
    net=Page(parent.core.seed)
    v=net.load_state_dict(d["model"],strict=False)
    assert set(v.missing_keys)=={"reader.weight","reader.bias","articulate.weight",
                               "receptor.weight"} and not v.unexpected_keys
    net.core.refresh()
    net.eval()
    stats=fit(net,keyworld.Deck("cpu"))
    old=d["ctx"]["live"]
    empty=net.initial(len(old.held))
    # Preserve all previous state, initialize only new unexposed cells.
    state=empty._replace(**old._asdict())
    d={**d,"ctx":{**d["ctx"],"live":state._asdict()}}
    path=ck.private(name)
    path.mkdir(exist_ok=False)
    saved=savefit(net,d,path,checkpoint,"rehearse_page",stats)
    assert ck.differences(saved.state_dict(),net.state_dict())==0


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    make(**vars(cli.parse_args()))
