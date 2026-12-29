"""Same TACK reactions with common, deterministic prefix calculations shared in evaluation."""
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tack_run as native
from tack_run import torch,sha,pin,fingerprint,save,read,setup,guard,verified,path,N,CHECK


@contextmanager
def common(clock):
    """One private table for one trial. No reuse of any post-prefix decisions."""
    from townhall_cell import Single
    assert type(clock) is Single and clock.graph is None
    assert not torch.is_grad_enabled() and not clock.net.training
    assert not any(p.requires_grad for p in clock.net.parameters())
    assert clock.buf.shape==(1,28357) and clock.buf.device.type=="cpu"
    params=tuple((id(p),p._version) for p in clock.net.parameters())
    seen={}
    stats=dict(calls=0,hits=0,steps=0,saved=0)
    call=clock.advance

    def advance(lists,state=None):
        one,=lists
        assert len(one)>0 and clock.current.count_nonzero()==0
        assert state is None or (state.shape==clock.buf.shape and state.isfinite().all())
        stats["calls"]+=1
        stats["steps"]+=len(one)
        start=clock.ticks
        key=tuple(one),None if state is None else fingerprint(state)
        if key in seen:
            origin,raw,body,voltage,tail=seen[key]
            assert state is None or torch.equal(origin,state)
            clock.buf.copy_(body)
            clock.v.copy_(voltage)
            clock.x.copy_(tail)
            clock.ticks+=len(one)
            stats["hits"]+=1
            stats["saved"]+=len(one)
            return raw.clone(),body.clone()
        raw,body=call(lists,state)
        assert torch.equal(body,clock.buf) and clock.ticks==start+len(one)
        assert int(clock.x.item())==one[-1] and clock.current.count_nonzero()==0
        seen[key]=(None if state is None else state.clone(),raw.clone(),body.clone(),
                   clock.v.clone(),clock.x.clone())
        return raw,body

    with patch.object(clock,"advance",advance):
        yield stats
    assert params==tuple((id(p),p._version)for p in clock.net.parameters())


def locations(h,i):
    original=native.place(h,i)
    root=original/"shared"
    assert root.resolve()==root
    root.mkdir(exist_ok=True)
    return original,root


def block(folder,original,cfg,n,phase):
    row=verified(folder,n,phase,cfg)
    assert row["script"]==sha(Path(__file__))
    t=row["cost"]
    assert t["hits"]==60 and t["steps"]>t["saved"]>0 and 80<t["calls"]<100
    assert 0<row["seconds"]<3600
    for version in ("check","exam","repeat"):
        if path(original,n,version).is_file() and (n in CHECK or version!="check"):
            # Both calibrations and all available direct observations are binding.
            prior=verified(original,n,version,cfg)
            assert prior["proof"]==row["proof"]
    return row


@torch.no_grad()
def run(h,i,phase):
    assert phase in ("check","exam","repeat")
    t=time.monotonic()
    original,folder=locations(h,i)
    guard(original,t,12*2**20)
    cfg,history,models=native.stamp(h,i)
    for n in CHECK:
        verified(original,n,"check",cfg)
        if phase!="check":block(folder,original,cfg,n,"check")
    actor,receipt=native.grouped(lambda:native.lab.load(h,i,"returning","joint"))
    assert receipt["sha"]==cfg["pack"]
    assert fingerprint(actor.author.command.state_dict())==cfg["controls"]["direct"]["params"]
    start=native.identity(actor)
    reverse=phase=="repeat"
    schedule=CHECK if phase=="check"else list(range(N))[::-1 if reverse else 1]
    passed=0.
    with native.sim.model.routed(actor.author.net,"slow"):
        for n in schedule:
            dest=path(folder,n,phase)
            if not dest.exists():
                begin=time.monotonic()
                with common(actor.author.clock) as stats:
                    values=native.trial(actor,models,h,i,n,history,reverse,t)
                proof=dict(n=n,cfg=pin(cfg),**values)
                assert stats["hits"]==60 and 80<stats["calls"]<100,stats
                if n in CHECK:assert proof==verified(original,n,"check",cfg)["proof"]
                if reverse:assert proof==verified(folder,n,"exam",cfg)["proof"]
                guard(original,t,4*2**20)
                save(dest,dict(proof=proof,digest=pin(proof),seconds=time.monotonic()-begin,
                               cost=stats,script=sha(Path(__file__))))
            row=block(folder,original,cfg,n,phase)
            passed+=row["seconds"]
            assert passed<3600
            guard(original,t)
            print("TACK shared",i,phase,n,row["cost"],round(passed,2),flush=True)
    assert native.identity(actor)==start and native.parent.cell.parent.offer is native.parent.cell.ORIGINAL
    assert all(cfg["controls"][a]["params"]==fingerprint(m.state_dict())for a,m in models.items())
    guard(original,t)


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
