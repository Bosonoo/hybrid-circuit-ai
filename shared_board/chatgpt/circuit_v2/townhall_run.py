"""TOWNHALL. CPU restart and a GPU parity check against the unmodified writer."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from townhall_pack import model,folder,code,guard,train,sha,torch,pin,save,read,fingerprint,source

PANELS=("ask","act")


def info(d):
    tag=read(d/"sealed.json")
    assert tag["cfg"]["code"]==code()
    return tag


def check(t,n):
    return dict(model=fingerprint(t.net.state_dict()),arm=t.arm,condition=t.condition,
        words=pin(t.lex.legal),live=sum(model.VALUES),n=n)


def outputs(r,i):
    result=[]
    for field in (r["tape"]["ids"],r["attempt"],r["routes"]):
        result.append([k for k in field[i]if k>=0])
    return dict(pieces=pin(result[0]),raw=pin(result[1]),route=pin(result[2]),
                length=len(result[0]),invalid=r["tape"]["bad"][i],ended=int(result[0][-1]==3))


def save_once(path,record):
    if path.exists():assert read(path)==record
    else:save(path,record)


def test_rejection(path,real):
    try:model.verified(path,("0"if real[0]!="0"else "1")+real[1:],512*1024)
    except ValueError:return True
    raise AssertionError("wrong reference accepted")


def archive(h,i,p,record,start):
    guard(h,start)
    d=folder(h,i)
    path=d/f"{p}.json"
    stamp=pin(record)
    if path.exists():
        assert read(path)["proof"]==record and read(path)["stamp"]==stamp
        return
    save(path,dict(stamp=stamp,seconds=time.monotonic()-start,proof=record))
    print("TOWNHALL",i,p,stamp[:14],round(time.monotonic()-start,2),flush=True)


def prove(h,i,phase):
    # No visit archive or training directory is loaded. Inputs come from the fixed generator.
    assert phase in ("ref","replay")
    start=time.monotonic()
    d=folder(h,i)
    tag=info(d)
    guard(h,start)
    t=model.speaker(model.load(d/"writer.pt",tag["sha"]))
    cfg=check(t,1)
    assert cfg["model"]==tag["cfg"]["model"]
    cfg.update(package=tag["sha"],seed=i,runner=sha(Path(__file__)),engine=str(torch.__version__))
    warm=phase=="ref"
    if warm:
        intro,out=model.advance(t,source.deck()[48][5],limit=source.LIMIT)
        assert all(source.deck()[j][5]==source.deck()[48][5]for j in range(48,52))
        target=d/"state.pt"
        if not target.exists():model.snapshot(target,tag["sha"],t,out)
        proof=sha(target)
        assert all(torch.equal(a,b)for a,b in zip(out,model.resume(target,proof,tag["sha"],t),strict=True))
        assert test_rejection(target,proof)
        before=dict(sha=proof,opening=outputs(intro,0),initial=fingerprint(out),
                    ticks=t.clock.ticks,bytes=target.stat().st_size)
        save_once(d/"boundary.json",before)
    else:
        before=read(d/"boundary.json")
        out=model.resume(d/"state.pt",before["sha"],tag["sha"],t)
        assert fingerprint(out)==before["initial"]
        assert test_rejection(d/"state.pt",before["sha"])
        try:model.resume(d/"state.pt",before["sha"],"0"*64,t)
        except ValueError:pass
        else:raise AssertionError("model identity")
    tasks=[(j,p)for j in range(48,52)for p in PANELS]
    results={}
    for j,p in tasks[::1 if warm else -1]:
        guard(h,start)
        t.clock.ticks=before["ticks"]
        owner=source.deck()[j]
        question,=owner[-1][p]
        answer,state=model.advance(t,question,out,source.LIMIT)
        first=fingerprint(state)
        more,done=model.advance(t,owner[7],state,source.LIMIT)
        assert fingerprint(out)==before["initial"]and fingerprint(state)==first
        results[j,p]=dict(j=j,panel=p,question=pin(question),response=outputs(answer,0),post=outputs(more,0),
                      steps=t.clock.ticks-before["ticks"],markers=pin([answer,more]),state=first,final=fingerprint(done))
    assert fingerprint(t.net.state_dict())==cfg["model"]
    record=dict(cfg=cfg,before=before,data=[results[q]for q in tasks])
    if not warm:
        receipt=read(d/"ref.json")
        assert receipt["proof"]==record and receipt["stamp"]==pin(record)
    archive(h,i,phase,record,start)


def gpu(h,i):
    from townhall_pack import original
    start=time.monotonic()
    d=folder(h,i);tag=info(d)
    guard(h,start)
    stats=[]
    def watch():
        guard(h,start)
        stats.append(source.fit.guard(h,start))
    watch()
    # Complete all model execution before opening the reference outputs.
    t=model.speaker(model.load(d/"writer.pt",tag["sha"]),True)
    cfg=check(t,12)
    assert cfg["model"]==tag["cfg"]["model"]
    cfg.update(package=tag["sha"],seed=i,runner=sha(Path(__file__)),engine=str(torch.__version__))
    found={}
    for b in range(4,8):
        deck=source.deck()[b*12:b*12+12]
        response,before=t.say([z[5]for z in deck],limit=source.LIMIT)
        initial=fingerprint(before)
        cases={}
        for p in PANELS:
            watch()
            reply,after=t.say([z[-1][p][0]for z in deck],before,limit=source.LIMIT)
            more,last=t.say([z[7]for z in deck],after,limit=source.LIMIT)
            cases[p]=dict(output=reply,next=more,initial=initial,prefix=[],saved=fingerprint(after),done=fingerprint(last))
            assert fingerprint(before)==initial
        found[str(b)]=dict(opening=response,before=initial,cases=cases)
    assert fingerprint(t.net.state_dict())==cfg["model"]
    ref,z=original(h,i)
    assert tag["cfg"]["source"]==pin(ref)
    for k,x in found.items():
        y=z["data"][k]
        assert x["before"]==y["before"]and x["opening"]==y["opening"]
        for p in PANELS:assert x["cases"][p]==y["cases"][p],(k,p)
    probes=[]
    for j in range(48,52):
        for p in PANELS:
            item=found["4"]["cases"][p]
            probes.append(dict(j=j,panel=p,response=outputs(item["output"],j-48),post=outputs(item["next"],j-48)))
    watch()
    archive(h,i,"check",dict(cfg=cfg,measured=pin(found),n=96,engine_steps=t.clock.ticks,temperature=max(stats),
                                allocation=torch.cuda.max_memory_allocated(),probes=probes),start)


if __name__=="__main__":
    assert not sys.flags.optimize and sys.flags.isolated
    h=Path(sys.argv[1])
    if sys.argv[2]=="check":
        for s in sys.argv[3:]:gpu(h,int(s))
    else:
        train.fit.setup()
        for s in sys.argv[3:]:prove(h,int(s),sys.argv[2])
