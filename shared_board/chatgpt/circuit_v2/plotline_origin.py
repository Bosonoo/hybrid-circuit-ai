"""PLOTLINE. Refit from generated practice before exporting any coefficients.

Never read a small model pickle for export. Only deterministic practice
currents and public-syntax weights are retained. No role or device heads.
"""
import os
from pathlib import Path
import sys
import json
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import castlinkr_run as ref
import castlinkr_cases as r
from castlinkr_run import m,c
from chapbook_data import unique,raw,alphabet,wait_disk
import rattan_cell as sensor
import plotline_contact as contact
from plotline_contact import w

LINKS={"linked":"combined","pooled":"pool"}


def stream(h):
    # The original alphabet maps to a finite set of electrical transforms
    # for spelling. Never use reserved words, entity labels or examples.
    chars=sensor.alphabet(h)
    vocab=json.loads((h/"v2books/edition1/alphabet.json").read_text(encoding="utf8"))["model"]["vocab"]
    table=sensor.constants(chars)
    marks=table.new_zeros((4096,1))
    for s,index in vocab.items():
        marks[index+8]=int(any(a in s for a in ".!?"))
    assert not ((marks[:,0]>0)&(table[:,0]==0)).any()
    assert table[:8,1:].count_nonzero()==marks[:8].count_nonzero()==0
    return torch.cat((table,marks),1)


def reproduce(h,i,kind,table):
    source=LINKS[kind]
    folder=ref.folder(h,i,source)
    data=c.practice(i)
    net=m.model(i,r.ARMS[source])
    plan=ref.config(i,net,data,source)
    opt=torch.optim.Adam(net.parameters(),lr=c.RATE,foreach=False,fused=False)
    measures=[]
    for step in range(1,c.STEPS+1):
        result=ref.update(net,opt,ref.packet(i,source,step))
        measures.append(result)
        if step==100:anchor=ref.mass(net)
        if step==110:check=ref.mass(net)
        if step%512==0:
            wait_disk(h)
            print("reproduced",i,kind,step,flush=True)
    # Only after independent fitting compare with the signed results.
    phase={k:w.read(folder/(k+".json"))["proof"]for k in ("pre","fit","exam","replay")}
    before,fit,trial,again=phase.values()
    assert before["plan"]==fit["plan"]==trial["plan"]==plan
    assert fit["trace"]==measures[100:] and before["trace"]==measures[:110]
    assert check==fit["restarted"]==before["restarted"] and anchor==before["anchor"]
    assert trial==again and trial["model"]==fit["model"]==ref.mass(net)
    assert trial["source"]==w.digest(folder/"fit.json") and fit["origin"]==w.digest(folder/"pre.json")
    assert w.digest(folder/"model.pt")==fit["saved"] and w.digest(folder/"step100.pt")==before["checkpoint"]
    small=contact.Letters(source=="pool")
    params=net.state_dict()
    omit={n for n in params if n not in small.state_dict()}
    assert omit=={"person.weight","person.bias","device.weight","device.bias"}
    small.load_state_dict({k:t for k,t in params.items()if k not in omit})
    built=contact.Binding(small,table)
    info=dict(fit=w.digest(folder/"fit.json"),replay=w.digest(folder/"replay.json"),
              full=trial["model"],hash=w.flat(small),params=contact.COUNT,schedule=plan["examples"]["schedule"],
              steps=len(measures),labels=2,proof=w.stamp(measures))
    return net.requires_grad_(False),built.requires_grad_(False),info


@torch.no_grad()
def compare(h,net,built,sets):
    tok=alphabet(h)
    gap=0.
    drift=0.
    seen=0
    checks=[]
    for part in sets:
        words,n=m.inputs(part)
        x=net(words,n,True)
        refm,refq=x[1:]
        currents=torch.cat((torch.nn.functional.normalize(
             (refq[:,None].bmm(refm))[:,0],dim=-1,eps=.03),refq),1)
        values=[[0,1,*tok(t),3,2]for t,a,b in part]
        size=max(map(len,values))
        table=torch.tensor([[0]*(size-len(v))+v for v in values])
        allv,tail=built.fold(table,built.initial(len(table)))
        actual=tail[:,-contact.READ:]
        # No examiner label or future role query enters the piece path.
        assert not allv[:,:-1].count_nonzero() and torch.equal(actual,allv[:,-1])
        gap=max(gap,float((actual-currents).abs().max()))
        matrix=tail[:,contact.C+2:contact.C+2+contact.D**2].reshape_as(refm)
        drift=max(drift,float((matrix-refm).abs().max()))
        assert max(gap,drift)<.001,(gap,drift)
        assert torch.equal(built(table[:,-1:],tail),tail)
        blank=torch.zeros(len(table),1,dtype=torch.long)
        assert not built(blank,tail).count_nonzero()
        # Future changes after an identical prefix cannot change earlier state.
        length=size//2
        other=table.clone()
        other[:,length:]=8
        first,mid=built.fold(other[:,:length],built.initial(len(table)))
        second,end=built.fold(table[:,length:],mid)
        assert torch.equal(torch.cat((first,second),1),allv)and torch.equal(end,tail)
        after=built(torch.full_like(blank,27),tail)
        assert torch.equal(after,tail)
        checks.append(w.stamp(actual.tolist()))
        seen+=len(table)
    return dict(decks=len(sets),seen=seen,difference=gap,matrix=drift,stamp=w.stamp(checks))


def make(h,i,check_only=False):
    assert sys.flags.isolated and not sys.flags.optimize and i in (1,2,3)
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    wait_disk(h)
    table=stream(h)
    samples=[r.chunk(i,"combined",n)for n in (1,257,1281,2048)]
    pieces={"letter.f32":table.numpy().astype("<f4").tobytes()}
    reference={}
    for kind,source in LINKS.items():
        if check_only:
            net=m.model(i,r.ARMS[source])
            small=contact.Letters(source=="pool")
            small.load_state_dict({k:v for k,v in net.state_dict().items() if k in small.state_dict()})
            built=contact.Binding(small,table)
            audit=compare(h,net,built,samples)
            print("practice only",kind,audit,flush=True)
            continue
        net,built,item=reproduce(h,i,kind,table)
        # Compare currents without scoring held decisions. Exact input text
        # stays local. Only the pre-existing generated exam tapes are eligible.
        checks=compare(h,net,built,samples+list(r.decks(i).values()))
        item["letters"]=checks
        reference[kind]=item
        b=b"".join(t.detach().numpy().astype("<f4").tobytes()for t in built.field.parameters())
        assert len(b)==4*contact.COUNT and w.hashlib.sha256(b).hexdigest()==item["hash"]
        pieces[kind+".f32"]=b
        print(i,kind,checks,flush=True)
    if check_only:return
    # The evidence of these checks is local. Numeric hashes and dimensions only
    # enter the exported contact manifest.
    parent=h/f"v2seafoldapproved{i}"
    assert w.digest(parent/"accepted.f32")==w.PARENTS[i-1]
    cfg=dict(seed=i,parent=w.PARENTS[i-1],alphabet=w.ALPHABET,
         payload={k:w.hashlib.sha256(b).hexdigest() for k,b in pieces.items()})
    evidence=dict(seed=i,controls=reference,files={z:w.digest(Path(__file__).with_name(z+".py"))
          for z in ("rattan_cell","plotline_contact","plotline_origin","castlinkr_run","castlinkr_cases")})
    target=h/f"v2plotline{i}"
    target.mkdir(exist_ok=True)
    assert target==target.resolve()and h==target.parent
    for k,v in pieces.items():assert unique(target/k,v)==cfg["payload"][k]
    evidence["contact"]=unique(target/"contacts.json",raw(cfg))
    unique(target/"audit.json",raw(evidence))
    for kind in LINKS:
        restored=contact.load(target,kind,"cpu")
        assert w.flat(restored)==reference[kind]["hash"]
    source=h/f"v2chapbook{i}"
    info=w.read(source/"deck.json")
    for k,v in info["payload"].items():
        assert k in ("dialogue.i16","forks.i16","branches.json") and unique(target/k,(source/k).read_bytes())==v
    unique(target/"deck.json",raw(info))
    print("local only",i,evidence["contact"],flush=True)


if __name__=="__main__":make(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3:]==["check"])
