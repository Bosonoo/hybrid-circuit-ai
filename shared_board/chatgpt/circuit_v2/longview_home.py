"""Train one LONGVIEW phase under the same Windows power and cooling guard."""
from pathlib import Path
import argparse
import json
import shutil
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import longview_train as t
from hinge_home import Monitor
from longview_load import verify,origin
import hinge_kernel


def files():
    return {k:t.digest(Path(__file__).with_name(k+".py")) for k in
            ("hinge_home","hinge_local","hinge_kernel","longview_train","longview_load","longview_home")}


def run(root,arm,i,view,phase,attempt):
    assert sys.flags.optimize==0 and sys.flags.isolated and t.torch.cuda.is_available()
    name=arm+str(i)
    tag=view+name
    family=arm[4:]
    mode=arm[:4]
    parent,base=origin(root,arm,i)
    pre=phase=="pre"
    out=root/("v2longview"+phase+tag)
    prior=root/("v2longviewpre"+tag)
    fact=root/("v2longviewhome"+tag)/(phase+str(attempt))
    # Keep the same free space reserve during checkpoint writes.
    if shutil.disk_usage(root).free//2**20<12288+(635 if family=="balladlarge" else 88):
        raise RuntimeError("Insufficient free disk for full numerical state")
    if out.exists() or (not pre and not (prior/"u000100.pt").is_file()):
        raise FileExistsError("ineligible phase")
    fact.mkdir(exist_ok=False,parents=True)
    monitor=Monitor(fact,phase)
    dst=fact/"work"
    receipt=dict(arm=arm,seed=i,view=view,phase=phase,attempt=attempt,
                 backend="serial_order_nvrtc",
                 code=files(),origin=base,torch=str(t.torch.__version__))
    t.store(fact/"settings.json",receipt)
    try:
        monitor(0,True)
        hinge_kernel.enable()
        t.train(argparse.Namespace(device="cuda",seed=i,through=110 if pre else t.STEPS,
            view=view,data=root,mode=mode,family=family,origin=base,
            parent=parent/"parameters.f32",out=dst,restart=None if pre else prior),monitor)
        monitor(110 if pre else t.STEPS,True)
        cfg=json.loads((dst/"settings.json").read_bytes())
        events=[json.loads(row) for row in (dst/"progress.jsonl").read_bytes().splitlines()]
        proof=json.loads((dst/"proof.json").read_bytes())
        end=events[-1]
        assert end["kind"]=="finished" and cfg["origin"]==base and cfg["code"]==t.sources()
        assert receipt["code"]==files() and cfg["view"]==view
        ckpts={r["step"]:r["sha256"] for r in events if r["kind"]=="checkpoint"}
        assert set(ckpts)==({100} if pre else {t.STEPS})
        for num,digest in ckpts.items():
            assert t.digest(dst/f"u{num:06d}.pt")==digest
        if pre:
            assert end["through"]==110 and proof["target_step"]==110
            assert {r["step"] for r in events if r["kind"]=="port"}=={1,2,10}
        else:
            assert verify(cfg,events,proof,base,arm,i,view)==end
            assert json.loads((prior/"proof.json").read_bytes())==proof
        done=dict(step=end["through"],n=monitor.n,cooling=monitor.seconds,
                  total=time.monotonic()-monitor.start,samples=t.digest(monitor.path),
                  config=t.signature(cfg),proof=t.signature(proof),final=end["sha256"],
                  checkpoints=ckpts,runner=t.signature(receipt))
        if out.exists():
            raise FileExistsError("completed elsewhere")
        dst.rename(out)
        t.store(fact/"verified.json",done)
        if not pre:
            (out/"arrived").touch(exist_ok=False)
        print(tag,phase,round(end["rate"]),round(done["cooling"],2),"verified",flush=True)
    except BaseException as exc:
        t.store(fact/"stopped.json",dict(kind=type(exc).__name__,seconds=time.monotonic()-monitor.start,
                                          n=monitor.n,step=monitor.step))
        raise


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=t.ARMS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("view",choices=t.VIEWS)
    cli.add_argument("phase",choices=("pre","fit"))
    cli.add_argument("--attempt",default=1,type=int,choices=(1,2,3))
    run(**vars(cli.parse_args()))
