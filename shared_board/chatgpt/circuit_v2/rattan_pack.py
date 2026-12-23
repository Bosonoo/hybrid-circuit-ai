"""RATTAN. Freeze the actual incoming currents in practice, excluding any answers."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import sys
from pathlib import Path
from time import monotonic
import re
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rattan_cell as c
import whetstone_collect as d
import whetstone_train as fit
from whetstone_collect import package,w


def home(h,i):
    assert i in (1,2,3)
    folder=h/f"v2rattan{i}"
    folder.mkdir(exist_ok=True)
    return folder


def raw_messages(x):
    for seq in x.reshape(-1,x.shape[-1]).tolist():
        first=None
        for index,t in enumerate(seq):
            if t==1:
                assert first is None
                first=index
            if t==2:
                assert first is not None and all(j>=8 for j in seq[first+1:index-1])
                assert seq[index-1]==3
                yield seq[first:index+1]
                first=None
        assert first is None


def check_spelling(h,chars):
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(h/"v2books/edition1/alphabet.json"))
    assert len(chars)==4096
    for j in range(8,len(chars)):
        raw=codec.decode([j-8])
        assert re.sub("[^A-Za-z]+"," ",raw).lower().strip()==chars[j].strip()
        if chars[j].strip():assert (chars[j][0]==" ")==bool(re.match("[^a-zA-Z]",raw))


def reference(msgs,chars,region):
    # Independent test against the original one-word-at-a-time practice sensor.
    phrases=["".join(chars[j]for j in seq[1:-2]).split()for seq in msgs]
    counts=torch.tensor([len(z)for z in phrases])
    table={v:c.pulse(v)for seq in phrases for v in seq}
    raw=np.zeros((len(counts),int(counts.max()),c.WIDTH),np.float32)
    for j,text in enumerate(phrases):
        if text:raw[j,:len(text)]=np.stack([table[t]for t in text])
    return c.read(region,*region.signals(torch.from_numpy(raw),counts))


def recover(msgs,contact):
    length=max(map(len,msgs))
    tokens=torch.tensor([[0]*(length-len(r))+r for r in msgs])
    past=contact.initial(len(tokens))
    for x in tokens.unbind(1):
        past=contact(x[:,None],past)
    answer=past[:,-c.LINKS:]
    # An emitted answer never changes the currently held current.
    more=contact(torch.full_like(x[:,None],29),past)
    assert torch.equal(answer,more[:,-c.LINKS:])
    next_owner=torch.ones_like(x[:,None])
    assert torch.equal(contact(next_owner,more),contact(next_owner,contact.initial(len(x))))
    return answer


def aligned(seq,x,y):
    # Same masked response order as in the independent collector.
    positions=x.eq(2).long().flatten().cumsum(0).view_as(x)-1
    active=y.ne(-100)
    take=positions[active]
    assert int(take.min())==0 and int(take.max())==len(seq)-1
    assert torch.equal(take[x[active]==2],torch.arange(len(seq)))
    return take


def parity(h,i,x,contact,cols):
    writer,*_=d.author(h,i,"cpu")
    zero=d.cell.make(i,cols,"cpu")
    combined=c.Writer(writer,contact,zero).eval()
    entries=x[:1,:3].reshape(3,-1)[:,:128].contiguous()
    cut=49
    changed=entries.clone()
    changed[:,cut:]=12
    def trial(z,full=False):
        state=combined.initial(len(z))
        raw=writer.initial(len(z))
        turns=[]
        for t in z.unbind(1):
            y,state=combined(t[:,None],state)
            if full:
                base,raw,_=writer.stage(t[:,None],raw)
                assert torch.equal(base,y)
                assert all(torch.equal(a,b)for ga,gb in zip(raw,state[1:],strict=True)
                           for a,b in zip(ga,gb,strict=True))
            turns.append(torch.cat([y[:,0],state[0][0]],1))
        return torch.stack(turns,1)
    check=trial(entries,True)
    assert torch.equal(check[:,:cut],trial(changed)[:,:cut])
    assert entries.eq(2).any()and check[:,:,4096+c.SIZE-c.LINKS:].abs().max()>0
    return dict(same=1,causal=1,tokens=entries.numel(),cut=cut,zero=w.flat(zero))


@torch.no_grad()
def run(h,i,mode):
    d.check(h)
    assert mode in ("tiny","full")
    start=monotonic()
    base=d.location(h,i,"cpu")
    site=home(h,i)
    p=base/("smoke.json"if mode=="tiny"else "collect.json")
    audit=w.read(p)["proof"]
    cfg=audit["config"]
    assert cfg["seed"]==i and cfg["code"]==d.files()and cfg["picks"]==d.choices()
    _,lesson,_,_=package.paths(h,i)
    x,y,cols=d.course(lesson,cfg)
    n=2 if mode=="tiny"else d.N
    x,y=x[:n],y[:n]
    assert cols.tolist()==audit["columns"]
    chars=c.alphabet(h)
    check_spelling(h,chars)
    sensor=c.constants(chars)
    seq=list(raw_messages(x))
    take=aligned(seq,x,y)
    assert len(seq)==audit["turns"] and len(take)==audit["count"]
    proof=dict(seed=i,mode=mode,author=cfg["author"],columns=len(cols),collect=w.digest(p),
        size=c.SIZE,turns=len(seq),count=len(take),incoming=w.stamp(seq),
        table=c.w.digest(Path(__file__)),positions=w.stamp(take.tolist()),regions={})
    table={"positions":take}
    for arm in ("linked","pooled"):
        d.free(h)
        region,tag=c.load(h,i,arm)
        contact=c.Contact(region,sensor)
        differences=[]
        buf=[]
        for j in range(0,len(seq),128):
            batch=seq[j:j+128]
            observed=recover(batch,contact)
            compare=reference(batch,chars,region)
            err=float((observed-compare).abs().max())
            assert err<.001,err
            differences.append(err)
            buf.append(observed)
        check=parity(h,i,x,contact,cols)if mode=="tiny"else {}
        assert w.flat(region)==tag["region"]and not hasattr(region,"job")and not hasattr(region,"use")
        table[arm]=torch.cat(buf,0)
        assert len(table[arm])==len(seq)
        proof["regions"][arm]=dict(**tag,maximum=max(differences),check=check)
        print(i,mode,arm,"serial",max(differences),len(seq),round(monotonic()-start,2),flush=True)
    proof["pack"]=d.save_atom(site/(mode+".npz"),table)
    fit.write(site/(mode+".json"),dict(proof=proof,elapsed=monotonic()-start))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
