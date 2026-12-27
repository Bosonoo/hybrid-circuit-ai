"""CARRIAGE. Local operation only. Run from the study folder in isolated mode.

python -I -B carriage_run.py INPUTS TRIALS 2 after pre fit exam repeat
python -I -B carriage_run.py INPUTS TRIALS 2 before pre fit exam repeat

Pre, fit and the two exams use independent processes. After uses the same
verified 52M starting floats in each. No earlier optimizer or hidden state.
"""
from pathlib import Path
import sys,subprocess
sys.path.insert(0,str(Path(__file__).resolve().parent))
import study_buffer as cache

COURSES=("b8ffb6b12d73aa6600af062f5ee4fedb30ce7d2b771c1bfa8d0ac6e2f935468a",
         "911d9bb51dd238a591324eccb25a06f8924d1e698fc43c0a7569b9246c245308",
         "90a58f4debd5934fda246a9ca43b616a22ff8a26e2723a6bb2b1bae8265a24ee")
PANEL="1223f25ca271d5c426ea48e7d30a5d34407692b757810be29f6c0f2b7021330d"
PHASES=("check","pre","fit","exam","repeat")


def location(out,i,a):
    assert i in (1,2,3)and a in ("before","after")
    path=out/f"v2carriage{i}"/a
    assert path.resolve()==path and path.is_relative_to(out)
    return path


def writer(src,out,i,a):
    import worldschool_train as t
    import homeroom_pack as h
    from worldschool_train import w
    folder=location(out,i,a)
    home=cache.split(src,out)
    net,part,rest=t.base(home,i)
    pin=w.PARENTS[i-1]
    assert w.flat(net)==pin
    if a=="after":
        path,pin=cache.pin(out,"homeroom",i,"review")
        raw=sys.stdin.buffer.read(cache.SIZE+1)
        cache.verify(raw,pin)
        # Require the signed entire file, the fixed endpoint and a verified
        # training replay even if the earlier test of this writer failed.
        streamed=cache.mirror(out,path,raw)/path.parent.relative_to(out)
        record=h.verify(streamed,i,"review")
        assert record["whole"]==pin
        z=w.read(path.parent/"fit.json")
        assert z["whole"]==pin and z["end"]==32000 and len(z["tape"])==10
        assert z["tape"]==w.read(path.parent/"pre.json")["tape"]
        load=w.load_flat
        try:
            cache.local_wire(w,path,raw)
            w.load_flat(path,net,w.AMOUNT,pin)
        finally:w.load_flat=load
        del raw,streamed
        rest=w.flat(net,part)
    assert w.flat(net)==pin and w.flat(net,part)==rest
    assert sum(p.numel()for p in net.parameters()if p.requires_grad)==w.CHANGE
    assert sum(p.numel()for p in net.parameters())==w.AMOUNT
    assert sum(v.numel()for group in net.initial(1)for v in group)==28197
    assert sum(int(p.is_cuda)for p in net.parameters())==len(list(net.parameters()))
    return net,part,rest,pin


def runner(src,out,i,a,phases):
    import time
    from study_yielding import Cooperative
    assert phases and set(phases)<=set(PHASES)
    cache.split(src,out)
    location(out,i,a)
    data=b""
    if a=="after":
        f,mark=cache.pin(out,"homeroom",i,"review")
        tm=time.monotonic()
        with Cooperative(f)as file:data=file.read()
        cache.verify(data,mark)
        print("CARRIAGE verified input",i,round(time.monotonic()-tm,2),mark,flush=True)
    for phase in phases:
        cmd=[sys.executable,"-I","-B",str(Path(__file__).resolve()),str(src),str(out),str(i),a,"child",phase]
        subprocess.run(cmd,check=True,input=data,timeout=7200 if phase in ("exam","repeat")else 28800)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    src,out=map(Path,sys.argv[1:3])
    assert src==src.resolve()and out==out.resolve()and out!=src
    i,a=int(sys.argv[3]),sys.argv[4]
    if sys.argv[5]=="child":
        phase=sys.argv[6]
        assert len(sys.argv)==7 and phase in PHASES
        if phase in ("check","pre","fit"):
            from carriage_train import run
        else:
            from carriage_read import run
        run(src,out,i,a,phase)
    else:
        runner(src,out,i,a,sys.argv[5:])
