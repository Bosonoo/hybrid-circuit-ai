"""BREAKWATER. Start from a fresh model after pilot. Keep independent restart pairs."""
import io,sys,os,time,hashlib,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from breakwater_run import k,w,c,torch,prepare,recipe,Safety,LIMIT,path,put,SAVES


def digest_learner(job):
    h=hashlib.sha256()
    for p in job.part:
        for v in (p,*[v for _,v in sorted(job.opt.state[p].items())]):
            t=v.detach().cpu().contiguous().view(-1).view(torch.uint8)
            h.update(t.numpy())
    return h.hexdigest()


def large_file(p,data):
    assert not p.exists()
    pending=p.with_name(p.name+"."+str(time.time_ns())+".pending")
    if p.suffix==".pt":
        stream=io.BytesIO()
        torch.save(data,stream)
        raw=stream.getbuffer()
    else:
        raw=memoryview(data)
    n=raw.nbytes
    mark=hashlib.sha256(raw).hexdigest()
    with pending.open("xb",buffering=0) as f:
        # Sequential blocks avoid per-sector zero filling on removable storage.
        for i in range(0,n,16*2**20):
            block=raw[i:i+16*2**20]
            assert f.write(block)==block.nbytes
        os.fsync(f.fileno())
    assert pending.stat().st_size==n and w.digest(pending)==mark
    assert not p.exists()
    pending.rename(p)
    return mark,n


def load(p,stamp):
    assert p.is_file() and w.digest(p)==stamp
    return torch.load(p,map_location="cpu",weights_only=True)


def save(job,d,cfg,rows,tape,elapsed):
    at=rows[-1]["step"]
    assert at in SAVES
    start=time.monotonic()
    place=d/f"step{at}.pt"
    signature=digest_learner(job)
    head=dict(step=at,spec=w.stamp(cfg),proof=signature,full=w.flat(job.net),
              curve=w.stamp(rows),tape=w.stamp(tape))
    body=dict(receipt=head,model={n:v.detach() for n,v in job.net.named_parameters() if v.requires_grad},
              opt=job.opt.state_dict(),rows=rows,tape=tape,
              cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())
    if place.exists():
        file=w.digest(place)
        extra=load(place,file)
        assert extra["receipt"]==head and w.stamp(extra["rows"])==head["curve"]
        assert all(torch.equal(extra["model"][n],p.cpu())for n,p in body["model"].items())
        n=place.stat().st_size
    else:
        file,n=large_file(place,body)
    dt=time.monotonic()-start
    receipt=dict(head,file=file,bytes=n,seconds=dt,cumulative=elapsed+dt)
    put(d/f"step{at}.json",receipt)
    print("snapshot",job.seed,job.arm,at,round(dt,2),file,flush=True)
    return receipt


def resume(job,d,cfg,at):
    ticket=w.read(d/f"step{at}.json")
    assert ticket["step"]==at and ticket["spec"]==w.stamp(cfg)
    body=load(d/f"step{at}.pt",ticket["file"])
    assert all(ticket[n]==x for n,x in body["receipt"].items())
    assert set(body["model"])=={n for n,v in job.net.named_parameters()if v.requires_grad}
    with torch.no_grad():
        for n,p in job.net.named_parameters():
            if p.requires_grad:p.copy_(body["model"][n])
    job.opt.load_state_dict(body["opt"])
    assert w.flat(job.net)==ticket["full"] and digest_learner(job)==ticket["proof"]
    rows,tape=body["rows"],body["tape"]
    assert w.stamp(rows)==ticket["curve"] and w.stamp(tape)==ticket["tape"]
    assert [q["step"] for q in rows]==list(range(0,at+1,k.PERIOD))
    torch.set_rng_state(body["cpu"])
    torch.cuda.set_rng_state(body["cuda"])
    assert all(rows[-1][key]==v for key,v in job.measure(at).items())
    return rows,tape,ticket["cumulative"]


def numeric(job):
    record=job.step().cpu().tolist()
    assert all(math.isfinite(z) for z in record) and 0<=record[2]<=300
    return record


def learn(inputs,home,seed,arm,phase):
    assert phase in ("pre","fit")
    d=path(home,seed,arm)
    safety=Safety(home)
    start=safety.start
    torch.cuda.reset_peak_memory_stats()
    pilot=w.read(d/"pilot.json")
    assert pilot["permit"] and pilot["graph"] and pilot["steps"]==200
    job=prepare(inputs,home,seed,arm)
    cfg=dict(protocol=recipe(job),trainer=w.digest(Path(__file__)),pilot=w.digest(d/"pilot.json"))
    assert cfg["protocol"]==pilot["config"]
    out=d/(phase+".json")
    if out.exists():
        done=w.read(out)
        assert done["config"]==cfg
        print("verified",phase,done["end"],flush=True)
        return
    job.compile()
    assert job.check_graph(pilot["gradients"])
    if phase=="fit":
        pre=w.read(d/"pre.json")
        assert pre["config"]==cfg and pre["end"]==110 and len(pre["tape"])==10
    else:pre=None
    end=110 if not pre else k.END
    credit=0.
    tape=[]
    rows=[]
    for at in reversed(SAVES):
        if at<=end and (d/f"step{at}.json").exists():
            rows,tape,credit=resume(job,d,cfg,at)
            break
    if not rows:
        assert pre is None and job.measure(0)==pilot["initial"]
        rows=[dict(pilot["initial"],risk=0.,peak=0.,floor=300,limit=1.,rate=k.LR)]
    offset=rows[-1]["step"]
    job.at=offset
    if pre:
        assert offset>=100 and pre["curve"]==rows[:5] and tape==pre["tape"][:len(tape)]
        if offset==100:credit=pre["elapsed"]
    print("BREAKWATER",seed,arm,phase,offset,round(time.monotonic()-start,1),flush=True)
    floor=300
    risk=peak=0.
    stamps=[]
    for j in range(offset+1,end+1):
        if j%100==1:
            safety.sample()
            assert torch.cuda.max_memory_allocated()<=LIMIT and credit+time.monotonic()-start<8*3600
        stats=numeric(job)
        risk+=stats[0]
        peak=max(peak,stats[1])
        floor=min(floor,int(stats[2]))
        if 100<j<=110:
            check=dict(step=j,values=stats,proof=digest_learner(job))
            if pre:assert check==pre["tape"][j-101],j
            tape.append(check)
        if j%k.PERIOD==0:
            cap,eta=k.schedule(arm,j)
            assert job.at==j and all(g["lr"]==eta for g in job.opt.param_groups)
            row=dict(job.measure(j),floor=floor,risk=risk/k.PERIOD,peak=peak,limit=cap,rate=eta)
            rows.append(row)
            risk=peak=0.
            floor=300
            if j==200:assert all(row[z]==v for z,v in pilot["early"].items())
            if j==100 or j%500==0:
                print("train",seed,arm,j,row["practice"],row["monitor"],round(row["monitor_loss"],5),
                      round(time.monotonic()-start,2),safety.top,flush=True)
                stamps.append([j,time.monotonic()-start])
            if j in SAVES:
                assert job.fixed==job.untrained()
                save(job,d,cfg,rows,tape,credit+time.monotonic()-start)
    assert len(tape)==10 and (pre is None or tape==pre["tape"])
    if pre:assert rows[-1]["step"]==end
    safety.sample()
    proof=dict(config=cfg,curve=rows,tape=tape,end=end,whole=w.flat(job.net),offset=offset,
               elapsed=credit+time.monotonic()-start,seconds=time.monotonic()-start,
               maximum=safety.top,peak=torch.cuda.max_memory_allocated(),pause=safety.pause,clock=stamps)
    put(out,proof)
    print("BREAKWATER",seed,arm,phase,end,proof["elapsed"],proof["whole"],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    learn(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4],sys.argv[5])
