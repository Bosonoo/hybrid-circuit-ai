"""TWILL. Direct language. No examiner answer inside the live transition."""
from pathlib import Path
import sys
from time import monotonic
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twill_fit as learn
from twill_fit import c,cases,w,folder
import rattan_exam as parent
from rattan_exam import r


def load(h,i):
    d=folder(h,i)
    cal=w.read(d/"confirm.json")["proof"]
    assert cal==w.read(d/"fit.json")["proof"]
    assert cal["seed"]==i and cal["program"]==learn.scripts()
    net,book,_,proof=parent.source(h,i,"cpu","cpu","linked","full")
    assert cal["control"]["region"]==proof["region"]
    contacts={"linked":net.contact}
    clocks={}
    arms={}
    for arm in c.ARMS[1:]:
        ref=cal["parts"][arm]
        recv,verify=learn.reader(h,i,arm)
        assert all(ref[k]==v for k,v in verify.items())
        active=c.Contact(recv,c.sensor(h))
        w.load_flat(d/(arm+".f32"),active.convert,ref["count"],ref["map"])
        contacts[arm]=active.requires_grad_(False).eval()
    for a,contact in contacts.items():
        writer=c.Writer(net.writer,contact,net.interaction)
        params=sum(p.numel()for p in writer.parameters())
        assert not any(p.requires_grad for p in writer.parameters())
        clock=r.Clock(writer,"cpu")
        clocks[a]=clock
        arms[a]=dict(parameters=params,columns=clock.buf.shape[1],global_id=w.flat(writer),
                     reader=w.flat(contact),start=clock.proof,constants=contact.table.numel())
    assert arms["linked"]["global_id"]==proof["net"]
    return clocks,book,dict(parent=proof,arms=arms,calibration=w.digest(d/"fit.json"),
            check=w.digest(d/"confirm.json"),examiner=w.digest(Path(__file__)),
            code=learn.scripts(),platform=str(torch.__version__))


def prefix_state(lines,clocks,branch,verify):
    # Before the first reply, the owner's pieces are fixed. The original
    # author state evolves without a connection from the region. Share
    # that calculation only. No shared answers or delivered responses.
    base=clocks["linked"]
    prev=[s[:-1]for s in lines]
    assert all(s[-1]==2 for s in lines)
    _,before=base.advance(prev)
    states={"linked":before}
    size=max(map(len,prev))
    codes=torch.tensor([[0]*(size-len(s))+s for s in prev])
    for a in branch:
        if a=="linked":continue
        live=clocks[a]
        contact=live.net.contact
        s=contact.initial(len(lines))
        for k in codes.unbind(1):s=contact(k[:,None],s)
        z=torch.cat((s,before[:,c.original.SIZE:]),1)
        assert z.shape==live.buf.shape
        if verify:
            _,own=live.advance(prev)
            assert torch.equal(z,own)
        states[a]=z
    return states


def interrupted(h,i,arm,clocks):
    # A practice-only sanity check. Distinguish replay of a frozen
    # prefix from any condition relying on future pieces during input.
    encode=cases.alphabet(h)
    examples=cases.practice(i)[0][:12]
    lines=[[0,1,*encode(s),3,2]for s in examples]
    first=clocks[arm]
    before=prefix_state(lines,clocks,[arm],True)[arm]
    out,state=first.advance([[2]]*12,before)
    fresh,again=first.advance(lines)
    assert torch.equal(state,again)and torch.equal(out,fresh)
    return [r.freeze(out),r.freeze(again)]


def material(h,i,book):
    msgs=cases.prompts(h)
    groups={k:[msgs[tag]for tag in tags]for k,tags in cases.batches()}
    for n,part in enumerate(book["retained"]):
        assert len(part)==24
        for g in range(2):groups[f"old_{g}_{n}"]=part[g*12:g*12+12]
    assert len(groups)==90 and all(len(block)==12 for block in groups.values())
    rng=torch.Generator().manual_seed(cases.ROLL+i)
    roll=torch.rand((192,12),generator=rng,dtype=torch.float64)
    return groups,roll


def keep(p,obj):
    if p.exists():assert w.read(p)==obj
    else:w.write(p,obj)
    return w.digest(p)


@torch.inference_mode()
def run(h,i,phase):
    assert phase in ("probe","exam","replay")
    learn.check(h)
    start=monotonic()
    clocks,book,proof=load(h,i)
    d=folder(h,i)
    if phase=="probe":
        proof["checks"]={a:interrupted(h,i,a,clocks)for a in c.ARMS}
        learn.write(d/"probe.json",dict(proof=proof,seconds=monotonic()-start))
        print(i,phase,"unassisted parity",len(proof["checks"]),flush=True)
        return
    pilot=w.read(d/"probe.json")["proof"]
    assert all(pilot[k]==v for k,v in proof.items())
    mask=torch.tensor(book["legal"],dtype=torch.bool)
    groups,roll=material(h,i,book)
    proof.update(pilot=w.digest(d/"probe.json"),items={},worlds=w.stamp(groups),draws=r.freeze(roll.float()))
    replay=phase=="replay"
    order=list(groups)[::-1]if replay else list(groups)
    variants=list(c.ARMS[::-1]if replay else c.ARMS)
    for n,k in enumerate(order):
        learn.free(h)
        lines=groups[k]
        file=d/(k+".json")
        check=k.startswith("story_") or k in ("common_0_0","fresh_take_0_0","old_0_0")
        pre=prefix_state(lines,clocks,variants,check)
        evidence={}
        for arm in variants:
            x=pre[arm]
            code=r.freeze(x)
            tape,final=r.answer(clocks[arm],mask,[[2]]*12,x,roll if k.startswith("story_")else None)
            assert r.freeze(x)==code and r.freeze(final)==tape["end"]
            evidence[arm]=dict(before=code,record=tape)
        if replay:assert file.is_file()
        proof["items"][k]=keep(file,evidence)
        if n%10==9 or k.startswith("story_"):
            print(i,phase,k,n+1,sum(t.ticks for t in clocks.values()),round(monotonic()-start,2),flush=True)
    if replay:assert proof==w.read(d/"exam.json")["proof"]
    learn.write(d/(phase+".json"),dict(proof=proof,seconds=monotonic()-start,
                ticks={k:clock.ticks for k,clock in clocks.items()}))
    print(i,phase,len(proof["items"]),flush=True)


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
