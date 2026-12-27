"""TEMPER. Fresh-process full writer trials on the CALICOR deck.

The training kernel, schedule, downstream state, probes and scoring input rows
come from the unmodified CALICOR code. Only this process sees the intervention.
Run from this directory with -I -B. See TEMPER.md.
"""
import subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study_volumes import split
from study_yielding import Cooperative
import study_buffer as buf


MODES = ("native","attenuated","corrected")


def area(src,out):
    assert out.resolve()==out and src.resolve()==src and out!=src
    common = split(src,out)
    class Study(type(Path())):
        def __truediv__(self,folder):
            if self==out:
                for i in (1,2,3):
                    if folder==f"v2calicor{i}":
                        return out/f"v2temper{i}"
                return common/folder
            return Path(self)/folder
    home = Study(out)
    assert home/"v2books"==src/"v2books" and home/"v2calico1"==out/"v2calico1"
    assert home/"v2calicor1"==out/"v2temper1"
    return home


def install(arm=None):
    import calicor_train as u
    import calicor_read as rc
    import temper_cell as cell
    assert u is rc.m and u.t is rc.t and cell.CHOICES==MODES[1:]
    assert u.MODES=={"full":1.,"slow":.1}
    # Do this before calling any training, retention or exam routine.
    parent,config,code = u.t.base,u.config,rc.code
    rules = {k:u.w.digest(Path(__file__).with_name(k+".py")) for k in (
        "temper_cell","temper","redress_cell","study_reload","study_paced","study_writes")}
    def starting_point(h,i):
        assert arm in MODES
        net,part,fixed = parent(h,i)
        if arm!="native":
            cell.apply(net.base,arm)
        assert sum(v.numel() for v in net.parameters())==52464160 and u.w.flat(net)==u.w.PARENTS[i-1]
        return net,part,fixed
    def stamp(h,i,a,plan,signature):
        assert a in MODES
        return dict(**config(h,i,a,plan,signature),intervention=rules,rule=a)
    u.t.base = starting_point
    u.config = stamp
    rc.code = lambda:dict(**code(),**rules)
    u.MODES = {a:1. for a in MODES}
    rc.ARMS = MODES[1:]
    return u,rc


def compare(u,model,arm):
    """Check the actual large module and gradients on a reset-containing sequence."""
    from temper_cell import apply,reference
    torch = u.torch
    cell = model.base
    assert cell.retain and not cell.silent
    rng = torch.Generator("cuda").manual_seed(7456117)
    x = torch.tensor([[1,202,141,1017,15,2,21,41,41,0,1,86,17],
                      [9,7,300,2,192,57,1,8,44,8,8,2,4095]],device="cuda")
    n,t = x.shape
    def random(*a):
        return torch.randn(*a,generator=rng,device="cuda")
    prev = random(n,6144).tanh().requires_grad_(True)
    owner = torch.tensor([[0.],[1.]],device="cuda")
    drive = random(n,t,640).requires_grad_(True)
    delayed = random(n,640).requires_grad_(True)
    stim = random(n,t,640).requires_grad_(True)
    weight = random(n,t,6144)
    def check():
        bank,k,(last,speaker) = cell.deposit(drive,delayed,stim,x,(prev,owner))
        assert torch.equal(last,bank[:,-1]) and not bank[x==0].count_nonzero()
        assert torch.isfinite(bank).all() and bank.abs().max()<=1.000002
        gradients = torch.autograd.grad(.01*(weight*bank).sum()+k.mean(),[prev,drive,delayed,stim])
        assert all(g.count_nonzero() and torch.isfinite(g).all() for g in gradients)
        return [bank.detach(),k.detach(),last.detach(),speaker,*gradients]
    block = check()
    custom = arm!="native"
    if custom:
        del cell.deposit
    try:
        apply(cell,arm if custom else "original",reference)
        serial = check()
    finally:
        del cell.deposit
        if custom:
            apply(cell,arm)
    for x0,x1 in zip(block,serial,strict=True):
        torch.testing.assert_close(x0,x1,rtol=1.e-4,atol=5.e-6)
    return max(float((p-q).abs().max()) for p,q in zip(block,serial,strict=True))


def timing(home,u,arm):
    torch = u.torch
    dest = u.site(home,1,arm)
    dest.mkdir(parents=True,exist_ok=True)
    record = dest/"timing.json"
    assert not record.exists() and not (dest/"pre.json").exists()
    heat = u.a.Thermal()
    heat.sample(home)
    plan,x,y,contrasts = u.d.load(home,1,"plain")
    model,part,fixed = u.t.base(home,1)
    spec = u.config(home,1,arm,plan,fixed)
    u.p.fast.enable()
    err = compare(u,model,arm)
    opt = u.setup(model,part,arm)
    carry = model.initial(12)
    assert sum(v.numel() for g in carry for v in g)==28197*12
    x,y,c = [torch.from_numpy(z).to("cuda",dtype=torch.long) for z in (x,y,contrasts)]
    engine = u.a.Engine("plain",c)
    torch.cuda.reset_peak_memory_stats()
    u.p.STEP,u.p.FLOOR = u.a.RATE,u.a.FLOOR
    times,track = [],[]
    start = time.monotonic()
    for j in range(1,201):
        if j%25==1:
            heat.sample(home)
        tick = time.monotonic()
        r,carry = engine.tick(model,model,opt,carry,x[j-1],y[j-1],j,j-1,u.a.TOTAL,plan["sizes"][j-1])
        assert r["step"]==j and opt.param_groups[1]["lr"]==r["rate"]
        assert torch.cuda.max_memory_allocated()<=u.LIMIT
        if j in (1,100,200):
            r["nonzero"] = u.gradients(model,part)
        torch.cuda.synchronize()
        times.append(time.monotonic()-tick)
        track.append(r)
    heat.sample(home)
    assert engine.checks["identical"]==1 and engine.checks["changed"]==0
    vals = dict(spec=spec,history=track,elapsed=time.monotonic()-start,durations=times,steps=200,
                total=sum(times),gradient=err,cold=engine.cold,peak=torch.cuda.max_memory_allocated(),
                maximum=heat.top,final=u.w.flat(model),checks=engine.checks)
    assert vals["final"]!=spec["plain"]["parent"]
    print("TEMPER timing",arm,vals["total"],vals["peak"],u.t.note(record,vals),flush=True)


def ready(home,u):
    for a in MODES:
        test = u.w.read(u.site(home,1,a)/"timing.json")
        assert test["total"]<600 and test["maximum"]<86 and test["peak"]<=u.LIMIT
        assert test["total"]==sum(test["durations"]) and test["steps"]==len(test["history"])==200
        assert test["spec"]==u.config(home,1,a,u.w.read(u.d.root(home,1)/"plan.json"),
                                      test["spec"]["plain"]["fixed"])


def exams(src,out,i,arm):
    import json
    path = out/f"v2temper{i}"/arm
    mark = json.loads((path/"fit.json").read_text())["combined"]
    with Cooperative(path/"writer.f32") as handle:
        raw = handle.read()
    buf.verify(raw,mark)
    for p in ("exam","repeat"):
        subprocess.run([sys.executable,"-I","-B",str(Path(__file__).resolve()),str(src),str(out),
                        str(i),arm,p],input=raw,check=True,timeout=28800)


def run(src,out,i,arm,phase):
    assert i in (1,2,3) and arm in MODES
    assert phase=="timing" or arm!="native"
    home = area(src,out)
    if phase=="both":
        exams(src,out,i,arm)
        return
    u,rc = install(arm)
    if phase=="timing":
        assert i==1
        timing(home,u,arm)
    elif phase in ("pre","fit"):
        import study_paced as sp
        assert sp.sr.t is u.t and sp.sr.streaming is sp.sw
        ready(home,u)
        sp.sw.Sequential=sp.Sequential
        u.t.restore=sp.sr.restore
        sp.sw.install(u.t,out)
        u.learn(home,i,arm,phase)
    else:
        assert phase in ("exam","repeat")
        path = u.site(home,i,arm)
        raw = sys.stdin.buffer.read(buf.SIZE+1)
        buf.verify(raw,u.w.read(path/"fit.json")["combined"])
        buf.local_wire(u.w,path/"writer.f32",raw)
        rc.assess(home,i,arm,phase)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    run(*map(Path,sys.argv[1:3]),int(sys.argv[3]),*sys.argv[4:])
