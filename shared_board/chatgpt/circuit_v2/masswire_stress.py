"""MASSWIRE. Closed-loop perturbations of the background multiplier."""
import argparse
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pairwire_refit as study
import pairwire_stress as pair
from pairwire_grade import rows
from pairwire import table

CUT = 19
MAX = 4096
WIDTHS = (*range(6,65),96)
CHARS = 'abcdefx'


def code(values):
    return ''.join(CHARS[j] for j in values.tolist())


def channel(net, view, width):
    """Track five local sites and one background copy, including its feedback."""
    s, q, r, d = view.shape
    assert s==12 and r==6 and d==6 and width.shape==(s,q)
    p = view.new_zeros((q,6))
    h = view.new_zeros((q,1))
    path, drives = [], []
    for t in range(12):
        background = p[:,5:6]
        contrast = (p[:,:5]-background).sum(1,keepdim=True)
        mu = background+contrast/width[t,:,None]
        p = net.p(p,mu.expand_as(p),h,view[t])
        h = h + .9*(mu-h)
        path.append(12*p)
        drives.append(mu[:,0])
    z = torch.stack(path)
    assert torch.isfinite(z).all()
    return z,torch.stack(drives)


def project(z, y, roster):
    # Grades a fixed roster even when the current uses a different divisor.
    # At seven or more sites there are at least two unlit copies of slot 5.
    if roster > 6:
        z = torch.cat((z, z[...,5:6]),2)
    return pair.decisions(z,y)


def check_old(selection):
    lookup = {}
    for r in rows("history"):
        if r["sites"] >= 6 and r["seed"]==selection["seed"] and r["arm"]==selection["arm"]:
            key = r["sites"],r["case"]
            assert key not in lookup
            lookup[key] = r
    assert len(lookup)==7*36
    return lookup


def ordinary(net,tag,reverse):
    comp = check_old(tag)
    seen = {}
    order = torch.arange(36)
    if reverse:
        order=order.flip(0)
    labels = [pair.histories(6)[k] for k in order]
    v,y = pair.cues(6,labels)
    records = []
    for n in (WIDTHS[::-1] if reverse else WIDTHS):
        explicit,target = pair.cues(n,labels)
        assert torch.equal(y,target)
        full,mu,_ = pair.flow(net,explicit)
        a,m = pair.decisions(full,target)
        z,pulse = channel(net,v,torch.full((12,36),float(n),dtype=torch.float64))
        b,u = project(z,y,n)
        assert (mu-pulse).abs().max() < 1.e-10
        assert (full[:,:,:6]-z).abs().max() < 1.e-9
        assert (m-u).abs().max() < 1.e-9 and torch.equal(a,b)
        b = b[:,order]
        u = u[:,order]
        seen[n] = b
        if n in pair.SITES:
            for j in range(36):
                raw = comp.pop((n,j))
                assert b[:,j].tolist()==[raw[k] for k in ("opened","interim","ended")]
        records.append(dict(**tag,n=n,open=code(b[0]),first=code(b[1]),second=code(b[2]),
                            margin19=round(1e8*float(u[2,CUT])),
                            smallest=round(1e8*float(u.min()))))
    assert not comp
    return seen,records


def affected(seen):
    def bad(n):
        return seen[n][:,CUT].tolist()!=[0,0,1]
    if bad(6):
        return -1
    return next((n for n in range(7,65) if bad(n)),0)


def intervene(net,tag,seen,n,reverse,d):
    v,y = pair.cues(6,pair.histories(6))
    cols = torch.arange(12)[:,None]
    idx = torch.arange(MAX)
    widths = torch.where(((idx[None,:] >> cols) & 1) == 1, 6., float(n)).double()
    assert torch.equal(widths[:,0],torch.full((12,),float(n)))
    assert torch.equal(widths[:,-1],torch.full((12,),6.))
    choices = torch.zeros((3, 36, MAX), dtype=torch.long) - 12
    rank = torch.arange(MAX*36)
    if reverse:
        rank = rank.flip(0)
    for k,batch in enumerate(rank.split(512)):
        if k%48==0:
            study.guard(d)
        item = batch % 36
        masks = batch // 36
        z,_ = channel(net,v[:,item],widths[:,masks])
        picks,_ = project(z,y[:,item],n)
        choices[:,item,masks] = picks
    assert choices.min() >= -1 and choices.max() <= 5
    assert torch.equal(choices[:,:,0],seen[n])
    assert torch.equal(choices[:,:,-1],seen[6])
    for j,count in enumerate((16,256)):
        assert torch.equal(choices[j],choices[j,:,:count].repeat(1,MAX//count))
    out = []
    for j in range(36):
        out.append(dict(**tag,n=n,case=j,open=code(choices[0,j,:16]),
                        first=code(choices[1,j,:256]),second=code(choices[2,j])))
    return out


@torch.no_grad()
def run(d,reverse):
    output={"scan":[],**{f"gates_{k}":[] for k in (1,2,3)}}
    for i,a in (study.ARMS[::-1] if reverse else study.ARMS):
        net = study.trained(d,i,a).double()
        tag = dict(seed=i,arm=a)
        seen,records = ordinary(net,tag,reverse)
        output["scan"].extend(records)
        other = affected(seen)
        extra = {12} | ({other} if other > 0 else set())
        print(i,a,"confirmed, first 19",other,"time",round(time.monotonic()-study.START,2),flush=True)
        for n in sorted(extra,reverse=reverse):
            out = intervene(net,tag,seen,n,reverse,d)
            output[f"gates_{i}"].extend(out)
            print(i,a,n,"all subsets",round(time.monotonic()-study.START,2),flush=True)
    for key, block in output.items():
        block.sort(key=lambda v:(v["arm"],v["seed"],v["n"],v.get("case",-1)))
    return output


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    assert not (args.reverse and args.write)
    study.setup()
    d=study.folder(args.work)
    study.guard(d)
    for key,records in run(d,args.reverse).items():
        table("mass_"+key,records,args.write)
    study.guard(d)
    print("Verified",round(time.monotonic()-study.START,3))
