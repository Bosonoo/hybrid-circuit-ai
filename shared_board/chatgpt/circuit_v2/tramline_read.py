"""TRAMLINE. Independent full writer in ordinary single-tick precision.
The answering path receives only the actual conversations, never station labels.
"""
from pathlib import Path
import sys,gc,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tramline_train as train
from tramline_train import e,t,c,torch,w,Cooling
import blueleaf_read as b


def load(home,seed,arm):
    d=c.directory(home,seed,arm)
    run=w.read(d/"fit.json")
    ticket=w.read(d/f"step{train.END}.json")
    pre=w.read(d/"pre.json")
    assert run["config"]==pre["config"]and run["curve"][:5]==pre["curve"]and run["end"]==train.END
    assert run["tape"]==pre["tape"]and len(run["tape"])==10
    cfg=run["config"]
    for k,v in cfg["programs"].items():assert w.digest(Path(__file__).with_name(k+".py"))==v
    assert ticket["config"]==w.stamp(cfg)and ticket["curve"]==w.stamp(run["curve"])
    assert cfg["seed"]==seed and cfg["arm"]==arm
    file=d/f"step{train.END}.pt"
    assert ticket["file"]==w.digest(file)
    net,part=e.load(home,seed)
    r=torch.load(file,map_location="cpu",weights_only=True)
    assert r["method"]==cfg and r["at"]==train.END
    part.load_state_dict(r["model"],strict=True)
    assert w.flat(part)==ticket["trained"]==run["last"]and w.flat(net,part)==cfg["fixed"]
    assert w.flat(net)==run["whole"]
    net.requires_grad_(False)
    t.fast.enable(False)
    ref=dict(seed=seed,split=arm,n=train.END,recipe=w.stamp(cfg),fit=w.digest(d/"fit.json"),
             file=ticket["file"],whole=run["whole"],parent=cfg["parent"])
    return d,net,ref,run["curve"]


def choice(p):
    top=p.double().topk(2,dim=-1)
    tied=top.values[:,0]-top.values[:,1]<=1.e-6
    return p.argmax(-1),tied


def reply(clock,lines,mask):
    assert len(lines)==114
    out=[]
    for j in range(0,len(lines),12):
        group=lines[j:j+12]
        batch=list(map(list,group))+[list(group[0])]*(12-len(group))
        first,state=clock.advance(batch)
        assert torch.isfinite(first).all()
        unrestricted,ut=choice(first)
        used,tie=choice(first.masked_fill(~mask,-torch.inf))
        following,_=clock.advance([[x]for x in used.tolist()],state)
        assert torch.isfinite(following).all()
        end,et=choice(following.masked_fill(~mask,-torch.inf))
        # One station and one terminator is the full target. If the
        # second emission isn't a stop the exact response has failed.
        for i in range(len(group)):
            out.append([int(v[i])for v in (unrestricted,ut,used,tie,end,et)])
    return out


def test(raw,truth):
    exact=[]
    for (u,ut,a,at,s,st),key in zip(raw,truth,strict=True):
        k=int(a==key and not at)
        exact.append([int(u==key and not ut),k,int(s==3 and not st),k*int(s==3 and not st),int(a==3),int(ut),int(at or st)])
    cols=("raw","chosen","ended","complete","premature","raw_ties","ties")
    return {k:sum(v)for k,v in zip(cols,zip(*exact),strict=True)}


@torch.no_grad()
def run(home,seed,arm,phase):
    assert phase in ("exam","repeat")
    reverse=phase=="repeat"
    start=time.monotonic()
    cool=Cooling()
    cool.sample(home)
    d,net,ref,curve=load(home,seed,arm)
    dest=d/(phase+".json")
    if dest.exists():
        assert w.read(dest)["proof"]["ref"]==ref
        print(arm,seed,phase,"already checked")
        return
    book=w.read(home/f"v2seafoldcourse{seed}"/"queries.json")
    legal=torch.tensor(book["legal"],dtype=torch.bool)
    ids=t.b.encoder(home)
    letters=c.stations(ids)
    assert legal[letters].all() and legal[3]
    clock=b.Clock(net,"cuda")
    stages={}
    for k in (range(3,-1,-1)if reverse else range(4)):
        x=c.pack(ids,2,k)
        result=reply(clock,x,legal)
        stages[str(k)]=dict(question=c.c.seal(x),reply=result)
    gold=[letters[j]for j in c.labels(arm)[2]]
    for s in stages.values():s["score"]=test(s["reply"],gold)
    result=c.c.measure(curve,stages["0"]["score"]["raw"])
    # The live writer produces one continuous output per question.
    # Reset only between independent histories.
    tok=b.Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    older=b.old.evaluate(clock,book,tok,legal,[],reverse)
    marks=b.old.totals(older)
    assert sum(v["n"]for v in marks.values())==96
    stateproof=clock.proof
    calls=clock.ticks
    del clock
    gc.collect()
    torch.cuda.empty_cache()
    cool.sample(home)
    b.daily(home,seed,train.END,phase,d,net,ref)
    q=d/f"ordinary{train.END}_{phase}.json"
    daily=w.read(q)["proof"]
    assert daily["ref"]==ref and daily["whole"]==w.flat(net)==ref["whole"]
    tape=d/"old.json"
    if not tape.exists():
        assert not reverse
        t.note(tape,older)
    assert older==w.read(tape)
    proof=dict(ref=ref,clock=stateproof,stages=stages,old_file=w.digest(tape),retained=marks,
               ordinary=daily["summary"]["all"],ordinary_proof=w.stamp(daily),result=result,
               stability=c.c.stability(curve,result),calls=calls,
               scripts={k:w.digest(Path(__file__).with_name(k+".py"))for k in
                        ("tramline_read","blueleaf_read","worldschool_read","seafold_read","foreshadow_grade")})
    if reverse:assert w.read(d/"exam.json")["proof"]==proof
    cool.sample(home)
    t.note(dest,dict(proof=proof,seconds=time.monotonic()-start,top=cool.top))
    print("TRAMLINE",seed,arm,phase,result,[stages[str(k)]["score"]["complete"]for k in range(4)],
          proof["ordinary"]["complete"],round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])
