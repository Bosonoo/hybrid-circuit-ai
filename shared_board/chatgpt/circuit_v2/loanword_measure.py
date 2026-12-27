"""LOANWORD. Verified floor substitutions in the frozen NAMEPLATE state."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import loanword_fit as fit
import nameplate_measure as tester
import pinstripe_measure as blend
import vouch_run as support
from loanword_fit import c,sha,prior,pin,save,read,torch,fingerprint,DECK
from loanword_cases import SETS,ARMS,PANELS
from guestword_run import old,cell,order,rows,output
from guestword_counts import single
from loom_counts import buckets


def scripts():
    return {**support.scripts(),**blend.scripts(),**fit.files(),"loanword_measure":sha(Path(__file__))}


def models(home,i,a,base,stub):
    if a=="blend":
        floor,gate,_,meta=blend.load(home,i,"blend_vary",base,stub)
        entry,=[q for q in rows("runs","pinstripe")if q["seed"]==i and q["arm"]=="blend_vary"]
        assert meta["active"]==entry["active"]and meta["final"]==entry["final"]and meta["fit"]==entry["fit"]
        assert entry["replay"]==sha(blend.fit.path(home,i,"blend_vary")/"repeat.json")
        lesson=meta["course"]
        fitted=meta["fit"]
    else:
        gate,receipt=tester.fit.load(home,i,"vary")
        floor=base
        lesson=fitted="keep"
        if a in c.FIT:
            floor,_,end=fit.load(home,i,a,base)
            lesson=end["cfg"]["text"]
            fitted=sha(fit.path(home,i,a)/"fit.json")
    r,=[q for q in rows("runs","nameplate")if q["seed"]==i and q["arm"]=="vary"]
    assert fingerprint(gate.state_dict())==r["controller"]
    assert sha(tester.fit.path(home,i,"vary")/"repeat.json")==r["replay"]
    assert fingerprint(base.state_dict())==r["model"]and fit.lock(base)==fit.lock(floor)
    assert fingerprint(floor.state_dict())!=r["model"]or a=="keep"
    return floor,gate,dict(seed=i,arm=a,active=fingerprint(floor.state_dict()),controller=r["controller"],
         source=pin(r),deposit=r["model"],lesson=lesson,fit=fitted,deck=DECK,program=pin(scripts()))


def series(floor,gate,s,panel,which,method,timer):
    deck=[c.trial(which,panel,j)for j in range(48)]
    n=deck[0]["first"]
    memory=floor.initial(len(deck))
    subject=cell.empty(memory)
    steps=[]
    roots=[]
    details=[]
    for k in range(len(deck[0]["lines"])):
        seen=s.lines([v["lines"][k]for v in deck])
        args=(floor,gate,memory,seen,subject)
        start=time.perf_counter_ns()
        before=old.cell.ordinary.contact(*args)
        base=time.perf_counter_ns()
        core,detail=cell.contact(*args,way="base",method=method)
        end=time.perf_counter_ns()
        timer.append((base-start,end-base))
        slow,extra=cell.contact(*args,way="base",method=method,check=True)
        after,(signal,mode),(_,_,query),kept,prime,marks,gain=core
        assert torch.equal(after,before[0])and torch.equal(kept,slow[3])
        assert torch.equal(signal,slow[1][0])and all(torch.equal(v,extra[p])for p,v in detail.items())
        assert all(torch.equal(a,b)for a,b in zip(before[5],marks,strict=True))
        roots.append(fingerprint([memory,subject,after,kept,prime,gain]))
        if n<=k<n+3:
            steps.append((memory,query,signal,detail,marks))
            top=detail["focus"].topk(2,dim=1)
            details.append(dict(focus=top.indices[:,0].tolist(),old=(detail["focus"][:,0]*1.e5).round().long().tolist(),
                  gap=((top.values[:,0]-top.values[:,1])*1.e5).round().long().tolist(),
                  power=(detail["evidence"][:,0]*1.e5).round().long().tolist()))
        memory,subject=after,kept
    assert len(steps)==3
    return (deck,steps,roots),details



def judge(d,p,idx,extra,donor,floor,s,rev):
    deck,steps,roots=idx
    examiner=old.evaluate(s,floor,p,idx,donor,rev)
    linked=prior.pack(d,"invite",examiner,extra)
    front=steps[0]
    memory,query,_,detail,marks=front
    seen=s.lines([row["lines"][row["first"]]for row in deck])
    contact=cell.resonance(floor.activity(seen)[0],memory)
    power=cell.F.pad(contact.masked_fill(~seen[2],0.),(1,0))
    def direct(row,j):
        z=linked[j*3:j*3+3]
        assert all(x["j"]==j and x["t"]==n for n,x in enumerate(z))
        first=z[0]
        focus=first["focus"]
        slot=c.names.target(row)
        val=power[j,focus]
        good=power[j,slot]
        def triple(key):
            values=[single(y[key])[3] for y in z]
            return int(all(values))
        return dict(dataset=d,panel=p,j=j,target=pin(row),trial=pin(z),
            adequate=int(val>=.55),strength=round(float(val)*1.e6),address=int(slot==focus),
            oracle=int(good>=.55),ideal=round(float(good)*1.e6),written=first["written"],
            contact=first["point"],chain=first["depth"],all_nine=triple("settle"),
            flat=triple("base"),once=triple("once"),donor=triple("offset"),
            known=single(first["settle"])[5],holder=single(first["settle"])[1],
            place=single(z[1]["settle"])[2],rival=single(first["settle"])[4])
    return [direct(row,j)for j,row in enumerate(deck)],examiner


@torch.no_grad()
def measure(home,i,stage):
    start=time.monotonic()
    fit.guard(home,start)
    base,gate,s,meta=fit.parent(home,i)
    rev=stage=="repeat"
    for a in order(ARMS,rev):
        target=fit.path(home,i,a)
        model,reader,cfg=models(home,i,a,base,gate)
        f=target/(stage+".json")
        def original():return read(target/"exam.json")["proof"]
        if f.is_file():
            done=read(f)
            assert done["proof"]==original()and pin(done["proof"])==done["stamp"]
            assert done["proof"]["cfg"]==cfg
            continue
        begin=time.monotonic()
        table={}
        signatures={}
        # Near, Far and two new sets alter only the wording panel of Again.
        # Compute shared trials just once but keep separate examiner-offset controls.
        setup={}
        for d in order(SETS,rev):
            for p in order(c.probe.ALL,rev):
                call=d if d in c.names.SETS or p=="wording"else "again"
                if (call,p)not in setup:setup[call,p]=series(model,reader,s,p,call,"invite",[])
                setup[d,p]=setup[call,p]
                assert setup[d,p][0][0]==[c.trial(d,p,j)for j in range(48)]
            histories={}
            for k in order(range(len(c.probe.ALL)),rev):
                p=c.probe.ALL[k]
                donor=setup[d,PANELS[c.guest.OFFSET[k]]][0]if k<len(PANELS)else setup[d,"meaning"][0]
                idx,extra=setup[d,p]
                table[d,p],histories[p]=judge(d,p,idx,extra,donor,model,s,rev)
            records=pin([z for p in PANELS for z in histories[p]])
            path=pin([pin(setup[d,p][0][2])for p in PANELS])
            signatures[d]=[records,path]
            if (a=="keep"and d in c.names.SETS)or(a=="blend"and d in c.base.SETS):
                origin,ref=("nameplate","vary")if a=="keep"else("pinstripe","blend_vary")
                stat,=[z for z in rows("timing",origin)if (z["seed"],z["dataset"],z["arm"])==(i,d,ref)]
                assert stat["answers"]==records and stat["series"]==path
            fit.guard(home,start)
        examples=[r for d in SETS for p in c.probe.ALL for r in table[d,p]]
        assert cfg["active"]==fingerprint(model.state_dict())and cfg["controller"]==fingerprint(reader.state_dict())
        proof=dict(cfg=cfg,items=examples,series=signatures,scripts=scripts())
        stamp=pin(proof)
        if rev:assert proof==original()
        save(f,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-begin))
        del setup
        fit.guard(home,start)
        print("LOANWORD",i,a,stage,len(examples),stamp[:12],round(time.monotonic()-begin,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert sys.argv[2]in ("exam","repeat")
    for i in sys.argv[3:]:measure(Path(sys.argv[1]),int(i),sys.argv[2])
