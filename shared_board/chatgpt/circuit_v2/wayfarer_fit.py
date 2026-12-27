"""WAYFARER. Fit, verify continuation and prepare the bounded return."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crosstown_fit as f
import wayfarer_run as h
from wayfarer_run import k,w,torch,place,prepare,recipe,Safety,LIMIT,put,SAVES,END,EVERY


def learned(inputs,home,i,arm,phase):
    assert phase in ("pre","fit")
    d=place(home,i,arm)
    safety=Safety(home)
    start=safety.start
    torch.cuda.reset_peak_memory_stats()
    pilot=w.read(d/"pilot.json")
    assert pilot["permit"] and pilot["graph"] and pilot["steps"]==200
    assert pilot["reviews"]==100
    job=prepare(inputs,i,arm)
    cfg=dict(protocol=recipe(job),trainer=w.digest(Path(__file__)),pilot=w.digest(d/"pilot.json"))
    assert cfg["protocol"]==pilot["config"]
    out=d/(phase+".json")
    if out.exists():
        assert w.read(out)["config"]==cfg
        return
    job.compile()
    assert job.check_graph(pilot["gradients"])
    pre=w.read(d/"pre.json") if phase=="fit" else None
    if pre:
        assert pre["config"]==cfg and pre["end"]==110 and len(pre["tape"])==10
    end=END if pre else 110
    credit=0.
    rows,tape=[],[]
    for at in reversed(SAVES):
        if at<=end and (d/f"step{at}.json").is_file():
            rows,tape,credit=f.resume(job,d,cfg,at)
            break
    if not rows:
        assert pre is None and job.measure(0)==pilot["initial"]
        rows=[dict(pilot["initial"],risk=0.,peak=0.,floor=300,eta=0.,reviews=0,prior=0.)]
    offset=job.step_number=rows[-1]["step"]
    if pre:
        assert offset>=100 and pre["curve"]==rows[:5] and pre["tape"][:len(tape)]==tape
        if offset==100:
            credit=pre["elapsed"]
    print("WAYFARER",i,arm,phase,offset,round(time.monotonic()-start,1),flush=True)
    floor=300
    risk=peak=prior=0.
    reviews=0
    stamps=[]
    for j in range(offset+1,end+1):
        if j%100==1:
            safety.sample()
            assert torch.cuda.max_memory_allocated()<=LIMIT and credit+time.monotonic()-start<8*3600
        stats=f.numeric(job)
        assert job.step_number==j
        if j%EVERY==0:
            prior+=float(job.auxloss.detach())
            reviews+=1
        risk+=stats[0]
        peak=max(peak,stats[1])
        floor=min(floor,int(stats[2]))
        if 100<j<=110:
            check=dict(step=j,values=stats,proof=f.digest_learner(job),
                       lesson=h.review_position(j),wording=(j-1)%48,request=k.piece(job.lesson),rate=h.schedule(j))
            if pre:
                assert check==pre["tape"][j-101],j
            tape.append(check)
        if j%k.PERIOD==0:
            assert reviews==j//EVERY-(j-k.PERIOD)//EVERY
            row=dict(job.measure(j),floor=floor,risk=risk/k.PERIOD,peak=peak,
                     eta=h.schedule(j),reviews=reviews,prior=prior/reviews)
            rows.append(row)
            risk=peak=prior=0.
            reviews=0
            floor=300
            if j==200:
                assert all(row[z]==v for z,v in pilot["early"].items())
            if j==100 or j%500==0:
                print("train",i,arm,j,row["practice"],row["monitor"],round(row["prior"],5),
                      round(time.monotonic()-start,2),safety.top,flush=True)
                stamps.append([j,time.monotonic()-start])
            if j in SAVES:
                assert job.fixed==job.untrained()
                f.save(job,d,cfg,rows,tape,credit+time.monotonic()-start)
    assert len(tape)==10 and (pre is None or tape==pre["tape"])
    if pre:
        assert rows[-1]["step"]==END and sum(q["reviews"]for q in rows)==16000
    safety.sample()
    proof=dict(config=cfg,curve=rows,tape=tape,end=end,whole=w.flat(job.net),offset=offset,
               elapsed=credit+time.monotonic()-start,seconds=time.monotonic()-start,
               maximum=safety.top,peak=torch.cuda.max_memory_allocated(),pause=safety.pause,clock=stamps)
    put(out,proof)
    print("WAYFARER",i,arm,phase,end,proof["elapsed"],proof["whole"],flush=True)


def pack(inputs,home,i,arm):
    d=place(home,i,arm)
    book=w.read(d/"fit.json")
    early=w.read(d/"pre.json")
    assert early["curve"]==book["curve"][:5] and early["tape"]==book["tape"]
    assert len(book["tape"])==10 and book["end"]==END
    cfg=book["config"]
    assert cfg==early["config"] and cfg["trainer"]==w.digest(Path(__file__))
    assert cfg["pilot"]==w.digest(d/"pilot.json") and cfg["protocol"]==w.read(d/"pilot.json")["config"]
    record=w.read(d/f"step{END}.json")
    assert record["spec"]==w.stamp(cfg)
    data=f.load(d/f"step{END}.pt",record["file"])
    assert all(record[q]==v for q,v in data["receipt"].items())
    assert data["rows"]==book["curve"] and data["tape"]==book["tape"]
    net=k.create(inputs/f"v2seafoldcourse{i}",i,"open","cpu")
    assert w.flat(net)==cfg["protocol"]["initial"]
    params=dict(net.named_parameters())
    assert set(data["model"])==set(params)
    with torch.no_grad():
        for n,v in data["model"].items():
            assert v.shape==params[n].shape and torch.isfinite(v).all()
            params[n].copy_(v)
    checks=("pilot.json","pre.json","fit.json")+tuple(f"step{j}.json"for j in SAVES)
    raw=d/"writer.f32"
    if not raw.exists():
        w.dump_flat(raw,net)
    whole=w.digest(raw)
    assert raw.stat().st_size==4*w.AMOUNT and whole==w.flat(net)==book["whole"]==record["full"]
    files={n:[(d/n).stat().st_size,w.digest(d/n)] for n in (*checks,"writer.f32")}
    info=dict(seed=i,arm=arm,files=files,whole=whole,trainer=cfg["trainer"])
    if not (d/"return.json").exists():
        put(d/"return.json",info)
    assert w.read(d/"return.json")==info
    print("WAYFARER ready",i,arm,whole,flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    args=Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
    if sys.argv[5]=="pack":
        pack(*args)
    else:
        learned(*args,sys.argv[5])
