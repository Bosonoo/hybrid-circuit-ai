"""CUSTODY. Repeat the TWILL exam on four in-place adjustments and the old writer."""
from pathlib import Path
import sys
from time import monotonic
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import custody_fit as learn
from custody_fit import c,cases,w,folder
import rattan_exam as parent
from rattan_exam import r


def load(h,i):
    d=folder(h,i)
    cal=w.read(d/"fit.json")["proof"]
    receipt=w.read(d/"confirm.json")["proof"]
    assert receipt["fit"]==w.digest(d/"fit.json")and receipt["tests"]==cal["tests"]
    assert cal["config"]==receipt["config"]and cal["config"]["seed"]==i
    assert cal["config"]["scripts"]==learn.scripts()
    net,book,_,proof=parent.source(h,i,"cpu","cpu","linked","full")
    assert cal["config"]["dependency"]["region"]==proof["region"]
    contacts={"linked":net.contact}
    clocks={}
    arms={}
    for arm in c.ARMS[1:]:
        gate=c.Permission(i,arm)
        w.load_flat(d/(arm+".f32"),gate,c.count(gate),cal["final"][arm])
        contacts[arm]=c.Contact(net.contact.region,net.contact.table,gate).requires_grad_(False).eval()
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


# Keep the exact comparison batches, draws and prefix parity checks.
from twill_run import prefix_state,interrupted,material,keep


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
    proof["common_code"]=w.digest(Path(__file__).with_name("twill_run.py"))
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
