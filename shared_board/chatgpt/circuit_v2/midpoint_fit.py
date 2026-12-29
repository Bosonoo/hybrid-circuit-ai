"""MIDPOINT. Exact restart and learning through the current message, on one local GPU."""
from pathlib import Path
import sys,time,os,math,gc
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midpoint_material as source
import midpoint_cell as wire
import playroom_train as lab
from midpoint_material import (torch, ARMS, folder, ready, obtain, fingerprint, setup, earlier,
                               guard, schedule, pin, read, save, sha)
from fourfold_fit import snapshot, checkpoint, signed
from torch.nn import functional as F

MID = 1024
STEPS = 4096
EPS = 1.e-5
HOLD = 100


def start():
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
    setup()
    assert torch.cuda.is_available()
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    lab.accel.enable()


def code():
    return dict(fit=sha(Path(__file__)), material=pin(source.code()), read=sha(Path(wire.__file__)),
                scan=sha(Path(lab.accel.__file__)), circuit=sha(Path(wire.circuit.__file__)),
                sensor=sha(Path(wire.sensor.__file__)), provenance=sha(Path(lab.__file__)))


def config(info,arm):
    assert arm in ARMS
    return dict(seed=info["seed"],parent=pin(info),code=code(),arm=arm,head=info["head"],
                extra=wire.COUNTS[arm],lr=.004,base=EPS,clip=1,weight=.05,epochs=32,
                batches=STEPS,order=info["order"],engine=str(torch.__version__),
                device=torch.cuda.get_device_name(),driver=str(torch.version.cuda))


class Limit:
    def __init__(self,d):
        self.start = time.monotonic()
        self.d = d
        self.temperatures = []
        torch.cuda.reset_peak_memory_stats()
        self()

    def __call__(self,space=0):
        guard(self.d,self.start,space)
        self.temperatures.append(lab.old.status(self.d,self.start))

    def stats(self):
        torch.cuda.synchronize()
        self()
        return dict(seconds=time.monotonic()-self.start,peak=torch.cuda.max_memory_allocated(),
                    high=max(self.temperatures),samples=len(self.temperatures))


def place(h,i,arm):
    assert arm in ARMS
    d = folder(h,i)/arm
    assert d.resolve()==d
    d.mkdir(exist_ok=True)
    return d


def environment(h,i,stage):
    assert stage in ("check","lessons","questions")
    d = folder(h,i)
    check = Limit(d)
    info = ready(h,i)
    provider = obtain(d,"provider",info)
    assert fingerprint(provider["projection"])==info["basis"]
    assert fingerprint(provider["prefix"])==info["weights"]
    base = wire.Prefix(provider).cuda()
    # The CPU extraction is a plain dictionary. This digest also includes the container class.
    assert fingerprint(dict(base.state_dict()))==info["weights"]
    packet = obtain(d, "lessons" if stage=="check" else stage,info)
    if stage=="check":
        take = packet["index"][:32]
        # Keep original batch padding. All positions are still the actual source tokens.
        packet = {**{k:v[take] for k,v in packet.items() if k in ("site","body","ids")},
                  "index":torch.arange(32)}
    evidence = wire.Evidence(base,packet,check)
    if stage=="lessons":
        words = [evidence.totals[k] for k in schedule(i)]
        assert pin(words)==info["word_counts"] and sum(words)==info["lessons"]["words"]
    assert fingerprint(dict(base.state_dict()))==info["weights"]
    return info,provider,base,evidence,check.stats()


def state(m):
    return dict(head=m.head.state_dict(),adapter=m.changes())


def update(m,opt,batch,y):
    # Compute all inherited derivatives also for Fixed. Only the listed values reach Adam.
    m.zero_grad(set_to_none=True)
    logprob = m(batch)
    loss = F.nll_loss(logprob,y)
    paired = signed(logprob,"equal")
    target = loss + .05*paired
    target.backward()
    norm = torch.nn.utils.clip_grad_norm_(m.head.parameters(),1.,foreach=False,error_if_nonfinite=True)
    all_grad = torch.stack([v.grad.norm() for v in m.layer.parameters()])
    adjust = m.mutable()
    harm = torch.nn.utils.clip_grad_norm_(adjust,1.,foreach=False,error_if_nonfinite=True) if adjust else target.new_zeros(())
    opt.step()
    good = logprob.detach().argmax(1)==y
    stats = torch.stack([loss.detach(),paired.detach(),target.detach(),norm,all_grad.norm(),harm])
    assert torch.isfinite(stats).all()
    scaled = [round(v*1.e6) for v in stats.tolist()]
    return dict(nll=scaled[0],penalty=scaled[1],loss=scaled[2],grad=scaled[3],whole=scaled[4],
                applied=scaled[5],correct=int(good.sum()),groups=int(good.view(8,4).all(1).sum()))


def optimizer(m):
    groups = [dict(params=list(m.head.parameters()),lr=.004)]
    if m.adjust: groups.append(dict(params=m.mutable(),lr=EPS))
    return torch.optim.Adam(groups,foreach=False)


def initial(h,i):
    info,provider,base,obs,stats = environment(h,i,"check")
    d = folder(h,i)
    witness = []
    target = torch.arange(32,device="cuda")%2
    args = obs.batch(0)
    for arm in ARMS:
        m = wire.Reader(i,base,provider,arm).cuda().train()
        gap,logerr = wire.parity(m,provider,args)
        assert fingerprint(m.head.state_dict()) == info["head"]
        before = m.kept()
        snap = fingerprint(m.layer.state_dict())
        opt = optimizer(m)
        first = update(m,opt,args,target)
        assert m.kept()==before and fingerprint(m.head.state_dict())!=info["head"]
        assert (fingerprint(m.layer.state_dict())!=snap)==bool(m.adjust)
        assert first["grad"]>0 and first["whole"]>0 and (first["applied"]>0)==bool(m.adjust)
        for k,v in m.layer.named_parameters():
            assert (not torch.equal(v.detach().cpu(),provider["prefix"]["layers.5."+k])) == (k in m.adjust)
        # The two position/role predictors have no direct supervision on this course.
        used = sum(t.numel() for t in m.head.parameters() if t.grad is not None and t.grad.count_nonzero())
        witness.append(dict(arm=arm,cfg=pin(config(info,arm)),gap=gap,logerr=logerr,
                            first=first,active=used,model=fingerprint(state(m))))
        print("MIDPOINT check",i,arm,gap,logerr,used,first,flush=True)
        del m,opt
    assert len({pin({k:v for k,v in q["first"].items() if k!="applied"}) for q in witness})==1
    p = d/"check.json"
    if not p.exists():save(p,dict(proof=pin(witness),rows=witness,stats=stats))
    assert read(p)["rows"]==witness
    return witness


def previous(h,i,info):
    q = read(folder(h,i)/"check.json")
    v = q["rows"]
    assert pin(v)==q["proof"] and [z["cfg"] for z in v]==[pin(config(info,a)) for a in ARMS]
    return q["proof"]


def assign(m,state,arm):
    m.head.load_state_dict(state["head"],strict=True)
    m.apply_changes(state["adapter"],arm)


def checkpoint_at(d, j, cfg, receipt):
    r = checkpoint(d,j,cfg,receipt["mark"])
    seq = receipt["rows"]
    assert len(seq)==j and r["log"]==pin(seq)
    assert seq[-1]["model"]==fingerprint(r["net"]) and seq[-1]["optimizer"]==fingerprint(r["opt"])
    return r


def phase(h,i,arm,part,env):
    info,provider,base,obs,prep = env
    d = place(h,i,arm)
    watch = Limit(d.parent)
    check = previous(h,i,info)
    cfg = config(info,arm)
    pre = part=="pre"
    dest = d/(part+".json")
    if dest.exists():
        log = read(dest)
        assert log["cfg"]==cfg and log["control"]==check
        checkpoint_at(d,HOLD if pre else STEPS,cfg,dict(mark=log["mark"],rows=log["rows"][:HOLD] if pre else log["rows"]))
        return
    m = wire.Reader(i,base,provider,arm).cuda().train()
    parity = wire.parity(m,provider,obs.batch(0))
    stable = m.kept()
    assert fingerprint(m.head.state_dict())==info["head"]
    opt = optimizer(m)
    marks = {}
    log = []
    spent = 0.
    if not pre:
        saved = read(d/"pre.json")
        assert saved["cfg"]==cfg and saved["control"]==check and len(saved["rows"])==HOLD+10
        r = checkpoint_at(d,HOLD,cfg,dict(mark=saved["mark"],rows=saved["rows"][:HOLD]))
        assign(m,r["net"],arm)
        opt.load_state_dict(r["opt"])
        log = saved["rows"][:HOLD]
        assert log[-1]["optimizer"]==fingerprint(opt.state_dict()) and m.kept()==stable
        del r
        if (d/"mid.json").exists():
            middle = read(d/"mid.json")
            assert middle["cfg"]==cfg and middle["rows"][:110]==saved["rows"]
            r = checkpoint_at(d,MID,cfg,middle)
            assign(m,r["net"],arm)
            opt.load_state_dict(r["opt"])
            log = middle["rows"]
            spent = middle["seconds"]
            marks[MID] = middle["mark"]
            del r
    y = torch.arange(32,device="cuda")%2
    order = schedule(i)
    timed = time.monotonic()
    for j in range(len(log)+1,111 if pre else STEPS+1):
        k = order[j-1]
        update_record = update(m,opt,obs.batch(k),y)
        row = dict(j=j,batch=k,words=obs.totals[k],**update_record)
        if 100<=j<=110 or j in (MID,STEPS):
            row.update(model=fingerprint(state(m)),optimizer=fingerprint(opt.state_dict()))
            assert m.kept()==stable
        log.append(row)
        if not pre and j<=110: assert row==saved["rows"][j-1],(j,row)
        if j in (HOLD,MID,STEPS):
            watch(56*2**20)
            mark = snapshot(d,j,dict(step=j,cfg=cfg,net=state(m),opt=opt.state_dict(),log=pin(log)))
            marks[j] = mark
            if j==MID:
                save(d/"mid.json",dict(cfg=cfg,rows=log,seconds=time.monotonic()-timed,mark=mark))
        if j%128==0 or j==110:
            watch()
            assert spent+time.monotonic()-timed < 3600
        if j%512==0 or j==110:
            print("MIDPOINT",part,i,arm,j,"groups last",sum(z["groups"] for z in log[-128:]),
                  round(spent+time.monotonic()-timed,2),flush=True)
    model = fingerprint(m.layer.state_dict())
    assert (model==fingerprint(base.layers[-1].state_dict()))==(arm=="fixed") and m.kept()==stable
    assert fingerprint(dict(base.state_dict()))==info["weights"]
    if not pre:
        assert saved["rows"]==log[:110] and pin([r["words"] for r in log])==info["word_counts"]
    stats = watch.stats()
    save(dest,dict(cfg=cfg,control=check,rows=log,prep=prep,stats=stats,parity=parity,
               adapted=model,stable=stable,mark=marks[100 if pre else STEPS],
               middle=marks.get(MID),prior_seconds=spent,replay=0 if pre else 10))


def load(h,i,info,a):
    d = place(h,i,a)
    early,mid,end = (read(d/(p+".json")) for p in ("pre","mid","fit"))
    cfg = config(info,a)
    assert cfg==early["cfg"]==mid["cfg"]==end["cfg"]
    assert early["rows"]==end["rows"][:110] and mid["rows"]==end["rows"][:MID]
    assert end["middle"]==mid["mark"] and end["replay"]==10
    assert early["control"]==end["control"]==previous(h,i,info)
    assert [v["batch"] for v in end["rows"]]==schedule(i)
    assert pin([v["words"] for v in end["rows"]])==info["word_counts"]
    checkpoint_at(d,HOLD,cfg,dict(mark=early["mark"],rows=early["rows"][:HOLD]))
    states = {j:checkpoint_at(d,j,cfg,q)["net"] for j,q in ((MID,mid),(STEPS,end))}
    return states,early,end


def run(h,i,part,selection):
    if part=="check":
        assert selection=="all"
        initial(h,i)
    else:
        assert part in ("pre","fit")
        env = environment(h,i,"lessons")
        print("MIDPOINT prefix",part,i,env[-1],flush=True)
        for a in (ARMS if selection=="all" else [selection]):
            phase(h,i,a,part,env)
            gc.collect()
            torch.cuda.empty_cache()


if __name__=="__main__":
    start()
    run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2],sys.argv[4])
