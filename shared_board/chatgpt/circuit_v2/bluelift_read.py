"""BLUELIFT. Unchanged autonomous old and current tasks on the revised writer."""
from pathlib import Path
import sys,time,gc
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bluelift_run as tr
import blueleaf_read as blue
import campfire_run as fire
from campfire_run import guard,inputs,CASES,RANDOM,Tokenizer,b,Clock,c,produce,grade,totals,note
from bluelift_run import w,p,torch


def obtain(home,i,n):
    d=tr.place(home,i)
    old,base,control,entry,meta=tr.anchor(home,i)
    assert w.read(d/"pre.json")==w.read(d/"replayed.json")
    last,best,failed,checks=tr.chain(d,meta)
    assert n<=last["step"]and n>entry["step"]
    original=meta["revision"]["control"]["step"]
    assert n==original or (n==last["step"]and (failed==3 or (d/"done.json").is_file()))
    path,v=tr.find(d,n)
    net,part,fixed=p.base(home,i)
    assert meta["fixed"]==fixed and w.stamp(w.code())==base["code"]
    opt=torch.optim.Adam(part.parameters(),lr=p.STEP,foreach=False)
    p.resume(d,v["window"],meta,net,part,opt)
    assert w.flat(net,part)==fixed and w.flat(net)==v["writer"]
    tr.q.fast.enable(False)
    ref=dict(seed=i,split="bluelift",n=n,parent=w.PARENTS[i-1],active=w.CHANGE,
             file=v["file"],key=w.digest(path),window=v["window"],recipe=v["config"])
    return d,net,ref


@torch.no_grad()
def run(home,seed,n,phase):
    assert phase in ("exam","repeat")
    arm="bluelift"
    fire.fixture()
    guard(home)
    again=phase=="repeat"
    reference,net,ref=obtain(home,seed,n)
    before=w.flat(net)
    blue.daily(home,seed,n,phase,reference,net,ref)
    gc.collect()
    torch.cuda.empty_cache()
    blue.old.examine(home,seed,arm,n,phase,reference,net,ref,time.monotonic(),False)
    test=reference/f"eval{n}_{phase}.json"
    exam=w.read(test)["proof"]
    assert exam["whole"]==before and exam["ref"]==ref
    if again:assert exam==w.read(reference/f"eval{n}_exam.json")["proof"]
    start=time.monotonic()
    dest=reference/f"camp{n}"
    dest.mkdir(exist_ok=True)
    target=dest/(phase+".json")
    if target.exists():
        assert w.read(target)["proof"]["writer"]==before
        if again:assert w.read(target)["proof"]==w.read(dest/"exam.json")["proof"]
        return
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    ids=b.encoder(home)
    legal=torch.tensor(w.read(home/f"v2seafoldcourse{seed}"/"queries.json")["legal"],dtype=torch.bool)
    cards=[inputs(c.rows(a),ids)for a in (0,1)]
    assert cards==[inputs([{k:x[k]for k in ("story","discuss")}for x in c.rows(a)],ids)for a in (0,1)]
    draws=torch.from_numpy(c.noise())
    heat=[guard(home)]
    clock=Clock(net,"cuda")
    out={}
    for a in ((1,0)if again else (0,1)):
        out[str(a)]=produce(clock,legal,draws,cards[a],again,home)
        heat.append(guard(home))
    rows=grade(out,tok,legal)
    summary=totals(rows)
    tape=dest/"voices.json"
    if not tape.exists():
        assert not again
        note(tape,out)
    assert w.read(tape)==out and before==w.flat(net)
    code={k:w.digest(Path(__file__).with_name(k+".py"))for k in
          ("bluelift_read","bluelift_run","campfire_cases","campfire_run","blueleaf_read","seafold_read","seafold_verify",
           "worldschool_read","incharacter_grade","incharacter_cases")}
    audit=dict(seed=seed,arm=arm,step=n,ref=ref,writer=before,code=code,actual=w.digest(tape),
             tickets=w.stamp(out),items=rows,summary=summary,cases=CASES,rng=RANDOM,
             passed=w.stamp(cards),clock=clock.proof,ticks=clock.ticks)
    if again:assert w.read(dest/"exam.json")["proof"]==audit
    note(target,dict(proof=audit,seconds=time.monotonic()-start,temperatures=heat))
    print("BLUELIFT story",seed,arm,n,phase,summary,flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)==5
    run(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
