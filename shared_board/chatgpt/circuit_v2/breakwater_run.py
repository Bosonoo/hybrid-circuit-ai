"""BREAKWATER. Immutable pilot, timing and restart. Commands in BREAKWATER.md."""
import os,sys,time,json,math,shutil,subprocess,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import breakwater_core as k
from breakwater_core import w,c,torch

STIMULUS="de32175071a69f07fe9294932145d44084217f3ab54c756f7b31d5a7909b00c1"
LIMIT=13*2**29
WALL=8*3600
from breakwater_rule import SAVES
STEPS=200


def put(path,body):
    assert not path.exists()
    tmp=path.with_name(path.name+f".{os.getpid()}.pending")
    with tmp.open("xb") as f:
        if path.suffix==".pt":torch.save(body,f)
        else:f.write(json.dumps(body,separators=(",",":"),sort_keys=True,allow_nan=False).encode())
        f.flush()
        os.fsync(f.fileno())
    assert not path.exists()
    tmp.rename(path)
    if path.suffix==".json":assert w.read(path)==body
    return w.digest(path)


def path(home,seed,arm):
    assert seed in (1,2,3) and arm in k.ARMS and not any((p/".git").exists()for p in (home,*home.parents))
    loc=home/f"v2breakwater{seed}"/arm
    loc.mkdir(parents=True,exist_ok=True)
    return loc


def prepare(inputs,home,seed,arm):
    folder=inputs/f"v2seafoldcourse{seed}"
    if sys.platform=="win32":
        import quickstep
        quickstep.enable()
    if (inputs/"stimulus.json").exists():
        raw=w.read(inputs/"stimulus.json")
    else:
        import worldschool_balance as b
        raw=k.make_inputs(b.encoder(inputs))
    assert c.c.seal(raw)==STIMULUS
    return k.Course(folder,raw,seed,arm)


class Safety:
    def __init__(self,home):
        self.home=home
        self.top=0
        self.pause=0.
        self.start=time.monotonic()
        self.sample()

    def sample(self):
        if shutil.disk_usage(self.home).free<17*2**30:raise RuntimeError("storage floor")
        if time.monotonic()-self.start>WALL:raise RuntimeError("wall cutoff")
        t0=time.monotonic()
        held=False
        while True:
            s=subprocess.check_output(["nvidia-smi","--query-gpu=temperature.gpu","--format=csv,noheader,nounits"],text=True,timeout=15)
            temp=int(s.strip())
            self.top=max(temp,self.top)
            if not 0<temp<86:raise RuntimeError("heat")
            if temp<83 and not held or temp<=79:break
            if time.monotonic()-t0>300:raise RuntimeError("cooling pause")
            held=True
            time.sleep(2)
        if held:self.pause+=time.monotonic()-t0
        return temp


def recipe(obj):
    scripts=["breakwater_core","breakwater_run","grover_cases","tramline_cases","crosstown_core","breakwater_rule"]
    if sys.platform=="win32":scripts+=["quickstep"]
    return dict(seed=obj.seed,arm=obj.arm,initial=obj.initial,fixed=obj.fixed,base=w.stamp(w.code()),
            scripts={name:w.digest(Path(__file__).with_name(name+".py"))for name in scripts},
            size=w.AMOUNT,state=28197,active=obj.count,course=STIMULUS,training=k.piece(obj.lesson),
            targets=k.piece(obj.gold),total=k.END,frequency=k.PERIOD,save=list(SAVES),
            program=str(torch.__version__),capability=list(torch.cuda.get_device_capability()),
            stabilise=list(k.schedule(obj.arm,8001)),ending=list(k.schedule(obj.arm,k.END)),
            optimizer="fused AdamW",lr=k.LR,clip=1.,betas=[.9,.999],epsilon=1.e-8,
            decay=[group["weight_decay"] for group in obj.opt.param_groups],points=300,marks=600)


def pilot(obj,cool):
    cause=obj.causal()
    pre=obj.audit()
    torch.cuda.empty_cache()
    obj.compile()
    check=obj.check_graph(pre)
    zero=obj.measure(0)
    torch.cuda.synchronize()
    start=time.monotonic()
    times=[]
    for j in range(1,STEPS+1):
        row=obj.step()
        if j%k.PERIOD==0:
            assert torch.isfinite(row).all()
            end=obj.measure(j)
            times.append(time.monotonic()-start)
            if j%100==0:cool.sample()
    assert obj.untrained()==obj.fixed
    peak=torch.cuda.max_memory_allocated()
    seconds=time.monotonic()-start
    setup=start-cool.start
    compute=seconds*k.END/STEPS
    est=1.25*(compute+setup*3)+120
    allow=int(est<WALL and peak<=LIMIT)
    return dict(permit=allow,setup=setup,steps=STEPS,seconds=seconds,peak=peak,compute=compute,
               projection=est,elapsed=time.monotonic()-cool.start,maximum=cool.top,pause=cool.pause,
               times=times,graph=check,initial=zero,early=end,causal=cause,gradients=pre)


def run(inputs,home,seed,arm,phase):
    dest=path(home,seed,arm)
    cool=Safety(home)
    torch.cuda.reset_peak_memory_stats()
    job=prepare(inputs,home,seed,arm)
    config=recipe(job)
    out=dest/(phase+".json")
    if out.exists():
        v=w.read(out)
        assert v["config"]==config
        print("existing",seed,arm,phase,w.digest(out),flush=True)
        return
    print("BREAKWATER",seed,arm,phase,"active",job.count,config["initial"],flush=True)
    if phase=="pilot":
        z=pilot(job,cool)
        put(out,dict(config=config,**z))
        print("pilot",seed,arm,z["permit"],z["seconds"],z["projection"],z["peak"],z["maximum"],z["causal"]["prefix_gap"],flush=True)
        return
    raise ValueError(phase)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4],sys.argv[5])
