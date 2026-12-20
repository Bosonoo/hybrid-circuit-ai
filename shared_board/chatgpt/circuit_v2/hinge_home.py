"""Run HINGE in an isolated local CUDA interpreter with a serial-order scan.

One process per phase and arm. No changes to data, model or optimiser settings.
Power checks are observational. Waiting does not advance the training stream.
"""
from pathlib import Path
import argparse
import ctypes
import json
import shutil
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import hinge_train as t
from hinge_local import measurement
from hinge_load import verify
import hinge_kernel


def mains():
    # SYSTEM_POWER_STATUS is twelve bytes, of which ACLineStatus comes first.
    status=(ctypes.c_ubyte*12)()
    if not ctypes.WinDLL("kernel32").GetSystemPowerStatus(ctypes.byref(status)):
        raise OSError("No power status")
    return int(status[0])==1


def decide(d,cooling,starting):
    if d["celsius"]>=82 or d["disk"]<12288:
        raise RuntimeError("Thermal or disk limit")
    if not d["ac"]:
        return "power"
    if starting and d["free_mib"]<6656:
        return "busy"
    if d["celsius"]>=79 or (cooling and d["celsius"]>74):
        return "cool"
    return "run"


class Monitor:
    def __init__(self,folder,phase):
        self.path=folder/"samples.jsonl"
        self.start=self.check=time.monotonic()
        self.limit=720 if phase=="pre" else 4200
        self.seconds=0.
        self.step=0
        self.n=0

    def __call__(self,step,force=False):
        if not force and time.monotonic()<self.check:
            return
        cooling=False
        while True:
            q=measurement()
            now=time.monotonic()
            elapsed=now-self.start
            q.update(step=step,ac=mains(),since=elapsed,
                     disk=shutil.disk_usage(self.path.parent).free//2**20)
            self.n+=1
            with self.path.open("a",encoding="ascii") as f:
                f.write(json.dumps(q,allow_nan=False,sort_keys=True)+"\n")
            if elapsed>=self.limit:
                raise RuntimeError("Local time limit")
            action=decide(q,cooling,not step)
            if action=="run":
                break
            cooling=q["celsius"]>=79 or (cooling and q["celsius"]>74)
            time.sleep(4)
            self.seconds+=time.monotonic()-now
        self.check=time.monotonic()+4.
        self.step=step


def files():
    return {k:t.digest(Path(__file__).with_name(k+".py")) for k in
            ("hinge_home","hinge_local","hinge_kernel","hinge_train","hinge_load")}


def run(root,arm,i,view,phase,attempt):
    assert sys.flags.optimize==0 and sys.flags.isolated and t.torch.cuda.is_available()
    name=arm+str(i)
    tag=view+name
    family=arm[4:]
    mode=arm[:4]
    parent=root/("v2spindlefit"+name)
    last=json.loads((parent/"progress.jsonl").read_bytes().splitlines()[-1])
    assert (parent/"arrived").is_file() and last["kind"]=="finished" and last["through"]==10240
    base=last["sha256"]
    pre=phase=="pre"
    out=root/("v2hinge"+phase+tag)
    prior=root/("v2hingepre"+tag)
    fact=root/("v2hingehome"+tag)/(phase+str(attempt))
    if out.exists() or (not pre and not (prior/"u000100.pt").is_file()):
        raise FileExistsError("ineligible phase")
    fact.mkdir(exist_ok=False,parents=True)
    monitor=Monitor(fact,phase)
    dst=fact/"work"
    receipt=dict(arm=arm,seed=i,view=view,phase=phase,attempt=attempt,
                 backend="serial_order_nvrtc" if family!="equalres" else "native_gru",
                 code=files(),origin=base,torch=str(t.torch.__version__))
    t.store(fact/"settings.json",receipt)
    piece=t.piece
    def checked(stream,step):
        monitor(step)
        return piece(stream,step)
    try:
        monitor(0,True)
        hinge_kernel.enable()
        t.piece=checked
        t.train(argparse.Namespace(device="cuda",seed=i,through=110 if pre else t.STEPS,
            view=view,data=root,mode=mode,family=family,origin=base,
            parent=parent/"parameters.f32",out=dst,restart=None if pre else prior))
        monitor(110 if pre else t.STEPS,True)
        cfg=json.loads((dst/"settings.json").read_bytes())
        events=[json.loads(row) for row in (dst/"progress.jsonl").read_bytes().splitlines()]
        proof=json.loads((dst/"proof.json").read_bytes())
        end=events[-1]
        assert end["kind"]=="finished" and cfg["origin"]==base and cfg["code"]==t.sources()
        assert receipt["code"]==files() and cfg["view"]==view
        ckpts={r["step"]:r["sha256"] for r in events if r["kind"]=="checkpoint"}
        assert set(ckpts)==({100} if pre else {1024,2048,3072,4096})
        for num,digest in ckpts.items():
            assert t.digest(dst/f"u{num:06d}.pt")==digest
        if pre:
            assert end["through"]==110 and proof["target_step"]==110
            if tag=="plainbareballadlarge1":
                assert proof==json.loads((root/"v2hingelocalr/first/proof.json").read_bytes())
        else:
            assert verify(cfg,events,proof,base,mode,family+str(i))==end
            assert json.loads((prior/"proof.json").read_bytes())==proof
            assert t.digest(dst/"parameters.f32")==end["sha256"]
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
    finally:
        t.piece=piece


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=("onceballadlarge","bareballadlarge","barebriefbase","bareequalres"))
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("view",choices=t.VIEWS)
    cli.add_argument("phase",choices=("pre","fit"))
    cli.add_argument("--attempt",default=1,type=int,choices=(1,2,3))
    run(**vars(cli.parse_args()))
