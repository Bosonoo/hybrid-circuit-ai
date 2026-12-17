"""Privileged optical diagnostic. No trajectory or answer credit.

Use the real interrupted visit, frozen hand, existing acknowledged contacts,
and true ordered cell indices. A complete pass on the perceptual probe does
not imply action success. The alternative banks below use simulator glyphs
and are for diagnosis only. Integrated calibration is run by joint_visit.
"""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from torch.nn import functional as F

import assembly
import checkpoint as ck
import contract as io
from joint_visit import prepare
import paper_window as w
from page import header
import read_reply as rr
from tile_eye import Tiled,clear_cells,reilluminate
from visit_full import read,fp


@torch.no_grad()
def probe(marker,folder):
    d=read(marker,"cpu")
    meta=d["meta"]
    assert not meta["os_input"] and fp(meta["checkpoint"])==meta["digest"]
    net,_=assembly.load(meta["checkpoint"],"cpu")
    other=Tiled(net.core.seed)
    other.load_state_dict(net.state_dict(),strict=True)
    other.core.refresh()
    other.eval()
    state=d["state"]
    screen=d["screen"]
    style=meta["style"]
    origin=meta["origin"]
    pad=w.Pad("cpu")
    prepare(pad,style)
    n=len(screen.font)
    wanted=rr.conversation(n)[2][0]
    gold=torch.tensor([pad.encode(x)+[65] for x in wanted])
    assert bool((state.body.displacement==0.).all())
    old_file=ck.locate(marker).parent/f"visit_{origin}_base.json"
    source=json.loads(old_file.read_text())
    actual=[x["heard"] for x in source["turns"][-1]]
    # Equal physical samples are available for all 64 known symbols.
    # No hidden coordinates are used in the deployed policy.
    assert source["summary"]["lesson"]["matched"]==n*64
    bank=pad.glyphs[style,1:65].reshape(64,128)
    bank=bank/bank.amax(1,keepdim=True).clamp_min(.025)
    tiled=other.compress(bank).reshape(1,16,32).expand(n,-1,-1)
    rows=[]
    for mode in ("visible","hidden","uncovered"):
        pad.show_cursor=mode=="visible"
        before=state._replace(t=state.t*0+160)
        if mode=="uncovered":
            before=before._replace(body=io.rest(before.body.cursor*0.+torch.tensor([76.,124.])))
        obs,_,_=pad.observe(screen,before)
        light=obs.pixels[:,0,16:64].reshape(n,3,16,16,8).transpose(2,3).reshape(n,48,128)
        on=header(obs.pixels)[:,None]
        predictions=[]
        overlap=[]
        for j in range(gold.shape[1]):
            scan=F.one_hot(torch.full((n,),j),48).float()
            live=state.live._replace(scan=scan)
            seen=clear_cells(net,obs,live)
            ink=light[:,j]
            base=ink[:,:8].sort(1).values[:,3:4]
            x=(ink-base).abs()*seen
            x=x/x.amax(1,keepdim=True).clamp_min(.025)
            current=net.adapt(obs,x,live)
            tiles=other.adapt(obs,x,live._replace(recent=tiled))
            delta=(bank[None,:]*seen[:,None]-x[:,None]).square().sum(-1)
            full=reilluminate(net,x,torch.exp(-4000000.*delta),on)
            predictions.append(torch.stack([net.read(v).argmax(1) for v in (current,tiles,full)]))
            overlap.append(~seen.all(1))
        prediction=torch.stack(predictions,-1)
        hidden=torch.stack(overlap,1)
        for k,key in enumerate(("current","tiles","dense")):
            hits=prediction[k]==gold
            trans=[]
            for seq in prediction[k].tolist():
                seq=seq[:seq.index(65)] if 65 in seq else seq
                trans.append("".join(pad.charset[c] for c in seq))
            stats=dict(seed=net.core.seed,style=style,origin=origin,mode=mode,code=key,
                 n=n,exact=int(hits.all(1).sum()),symbol_count=hits.numel(),
                 errors=int((~hits).sum()),under=int((~hits&hidden).sum()),
                 exposed=int(hidden.sum()),observed_match=sum(a==b for a,b in zip(trans,actual)))
            rows.append(stats)
            print(key,mode,stats["exact"],stats["errors"],stats["under"],stats["observed_match"],flush=True)
    ck.record(folder/"cover.json",dict(marker=marker,seed=net.core.seed,rows=rows,
              sources=ck.source(),os_input=False,privileged=True))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--marker",required=True)
    a=cli.parse_args()
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    probe(a.marker,out)
