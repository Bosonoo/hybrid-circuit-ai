"""QUILTR. Attribution after a failed gate. Recheck evidence without changing the saved reader."""
from pathlib import Path
from statistics import median
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from report import output
ARMS=("normal","unit","goal","other","straight","yes")
PANELS=("word","second","blank","head4","lost4","head6","lost6")


def panels(actor,w):
    deck=w.b.deck()
    state=actor.blank(len(deck))
    for k in range(3):
        state,_=actor.receive(state,[v[0][k]for v in deck])
    gold=[(4,x[2][0][2])for x in deck]
    yield "word",state,[x[0][3]for x in deck],gold
    yield "second",state,["Which place did it go to?"]*48,gold
    yield "blank",(state[0]*0.,state[1]),[x[0][3]for x in deck],None
    for d in (4,6):
        trials=w.r.fresh(d)
        pre=actor.blank(len(trials))
        for texts in zip(*(v[0]for v in trials),strict=True):
            pre,_=actor.receive(pre,texts)
        available=[];missing=[];expected=[]
        for _,queries,path,cancel,absent,_ in trials:
            noun,=[word for word in w.a.WORD.findall(absent)if word in w.r.MISSING]
            known=absent.replace(noun,path[0])
            assert known in queries[2:]
            expected.append((3,path[1])if known==queries[2]else (5,path[-1]))
            missing.append(absent)
            available.append(known)
        yield "head"+str(d),pre,available,expected
        yield "lost"+str(d),pre,missing,None


def checked(actor,swap,state,lines,gold,tag):
    from quilt_cell import torch,route,F,ADDR,contact,PIECES,m
    reader=actor.reader
    floor=actor.floor
    X=actor.s.lines(lines)
    memory,prior=state
    addr,prob,initial,bankmode=floor.activity(X)
    _,(sg,_),(_,_,actual),_,_,(p,sites,_),audit=contact(floor,reader,memory,X,prior,check=True)
    old=prior[:,:ADDR]
    choice=audit["intent"]
    weight=(p[:,2:7].amax(1,True)-p[:,(0,1,7)].amax(1,True)).clamp_min(0.)
    visible=torch.cat((old[:,None],addr),1)
    # contact returns the already-normalized location probabilities.
    goal=F.normalize((sites[:,None]@visible).squeeze(1),dim=1,eps=1.e-5)
    assert torch.equal(actual,initial+weight*(goal-initial))
    _,normal=actor.receive(state,lines)
    baseline=route.chain(memory,actual)
    quality=reader.quality(route.features(baseline))
    assert torch.equal(quality,audit["quality"])
    _,signal=floor.return_signal(memory,actual,bankmode)
    precise=baseline.clone()
    precise[:,1,ADDR:]=signal[:,1].flatten(1)
    exact=(baseline[:,0,:ADDR])
    direct=F.normalize(exact,dim=-1,eps=1.e-4)
    precise[:,1,:ADDR]=(direct[:,None]@memory).squeeze(1)[:,:ADDR]
    versions=[]
    for arm in ARMS:
        # Only the proposed evidence veto changes. 'yes' is a destructive
        # control that grants every requested hop. Never used as a fix.
        key=goal if arm=="goal"else F.normalize(actual,dim=1,eps=1.e-5)if arm=="unit"else actual
        raw=route.chain(memory,key)if arm in ("unit","goal")else precise if arm=="straight"else baseline
        head=reader if arm!="other"else swap
        qs=head.quality(route.features(raw))
        access=qs>0
        if arm=="yes":access=torch.ones_like(access)
        depth=access.int().cumprod(1).sum(1)
        need=(choice>=3)&(choice<=5)
        high=access[:,0]&(~choice.eq(4)|access[:,1])
        block=need&~high
        after=torch.where(block,1,choice)
        if arm=="normal":
            assert torch.equal(after,audit["action"])
            assert torch.equal(depth*choice.eq(5),audit["hops"]*choice.eq(5))
        # Keep the original query and spelling path. Only the chain's
        # chosen stopping length can change the ordinal contact on a walk.
        index=depth if arm!="yes"else (quality>0).long().cumprod(1).sum(1).clamp_min(1)
        last=route.select(baseline,index)[:,ADDR:].reshape(-1,m.COUNT,m.BITS)
        last=F.normalize(last[:,:PIECES],dim=-1,eps=.05)
        scores=(last@actor.s.book.T).topk(2,dim=-1)
        valid=scores.values[:,:,0]>scores.values[:,:,1]+1.e-6
        words=torch.where(valid,scores.indices[:,:,0],-1).tolist()
        for j,r in enumerate(normal):
            intent=int(choice[j]);result=int(after[j])
            def num(h):return round(h[j].item()*1000000)
            if intent==5 and result==5 and arm=="normal":assert r["words"][2]==words[j]
            wanted,text=gold[j]if gold else (-1,None)
            hits=can=0
            if gold and intent==wanted:
                if wanted==5:
                    letters=[*actor.s.ids(text),3]
                    can=int(words[j][:len(letters)]==letters)
                else:can=actor.exact(r,wanted-2,text)
                hits=int(can and result==wanted and r["ok"])
            if arm=="normal"and gold:assert hits==actor.check(r,wanted,text)
            versions.append(dict(**tag,j=j,arm=arm,role=intent,operation=result,expected=wanted,
                  said=int(result not in (1,7)),correct=hits,spelling=can,request=int(intent==wanted),
                  gated=int(block[j]),first=int(need[j]and not access[j,0]),
                  second=int(intent==4 and access[j,0]and not access[j,1]),
                  hold=int(not access[j,0]),next=int(not access[j,1]),
                  a=num(qs[:,0]),b=num(qs[:,1]),active=num(weight[:,0]),norm=num(actual.norm(dim=1)),
                  site=int(r["site"]==0),belief=num(sites[:,0]),strength=num(key.norm(dim=1)),
                  cover=num((key*goal).sum(1)),power=num(raw[:,0,:ADDR].square().mean(1).sqrt())))
    return versions


def study(home,i,rev):
    import quilt_measure as a
    import quiltr_measure as b
    from quilt_measure import w,pin,guard,fingerprint,read,sha,base
    start=time.monotonic()
    folder=home/"v2quiltr27"/str(i)/"meter"
    assert folder.resolve()==folder and not any((p/".git").exists()for p in (folder,*folder.parents))
    folder.mkdir(parents=True,exist_ok=True)
    prior,s=base.load_base(home,i)
    floor=base.load(home,i,"keep",prior)[0]
    actors={}
    for k,lib in (("quilt",a),("quiltr",b)):
        reader,end=lib.f.load(home,i,"rc")
        fit,=[r for r in rows("fits",k)if r["seed"]==i and r["arm"]=="rc"]
        assert sha(lib.f.path(home,i,"rc")/"repeat.json")==fit["repeat"]
        assert end["cfg"]["floor"]==fingerprint(floor.state_dict())and fit["model"]==fingerprint(reader.state_dict())
        actors[k]=lib.Desk(s,floor,reader,"learn")
    saved={}
    for label in sorted(actors,reverse=rev):
        actor=actors[label]
        swap=actors["quilt"if label=="quiltr"else "quiltr"].reader
        for name,state,lines,gold in sorted(panels(actor,w),key=lambda x:x[0],reverse=rev):
            seal=fingerprint(state)
            tag=dict(seed=i,reader=label,panel=name)
            results=checked(actor,swap,state,lines,gold,tag)
            assert seal==fingerprint(state)
            saved[label,name]=results
            guard(home,start)
    values=[v for k in sorted(saved)for v in saved[k]]
    record=dict(data=values,seed=i,code=sha(Path(__file__)))
    if rev:assert record==read(folder/"exam.json")
    dest=folder/("repeat.json"if rev else "exam.json")
    if dest.exists():assert read(dest)==record
    else:a.save(dest,record)
    print("QUILTR meter",i,pin(record)[:12],round(time.monotonic()-start,2),flush=True)
    return values


def summary(data):
    result=[]
    by=buckets(data,"seed","reader","panel","arm")
    assert len(by)==6*len(PANELS)*len(ARMS)
    for i in (1,2,3):
        for name in ("quilt","quiltr"):
            native,=[x for x in rows("summary",name)if x["seed"]==i and x["arm"]=="rc"and x["method"]=="learn"]
            for panel in PANELS:
                for arm in ARMS:
                    trial=by[i,name,panel,arm]
                    ref=by[i,name,panel,"normal"]
                    assert [r["j"]for r in trial]==list(range(48 if panel in PANELS[:3]else 96))
                    assert all(x["role"]==y["role"]for x,y in zip(ref,trial))
                    def total(k):return sum(r[k]for r in trial)
                    if panel=="word"and arm=="normal":assert total("correct")==native["where"]
                    delta=lambda k:sum(x[k]<y[k]for x,y in zip(ref,trial))
                    result.append(dict(seed=i,reader=name,panel=panel,arm=arm,n=len(trial),
                      **{k:total(k)for k in ("request","site","said","correct","spelling","gated","first","second","hold","next")},
                      **{k:round(median(v[k]for v in trial))for k in ("a","b","active","norm","belief","strength","cover","power")},
                      added=delta("said"),fixed=delta("correct"),lost=sum(x["correct"]>y["correct"]for x,y in zip(ref,trial))))
    return result


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        home,phase=Path(sys.argv[1]),sys.argv[2]
        assert phase in ("exam","repeat")
        with torch.no_grad():data=[v for i in range(1,4)for v in study(home,i,phase=="repeat")]
        if phase=="repeat":
            for j in range(0,len(data),480):output(f"quiltr_meter_{j//480+1:03d}.csv",data[j:j+480])
            output("quiltr_source_001.csv",summary(data))
    if len(sys.argv)==1 or sys.argv[2]=="repeat":
        assert list(rows("source","quiltr"))==summary(list(rows("meter","quiltr")))
        print("QUILTR evidence comparison verified")
