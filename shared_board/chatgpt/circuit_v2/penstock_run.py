"""PENSTOCK. Disjoint trials on changed parameters in a frozen 52M circuit.

Only the 128-value outgoing-word trace can change. One policy per trial.
Never ask the comparison writer for an answer. Use generated output in
ordinary histories, with examiner substitutions scored and reported apart.
"""
from pathlib import Path
import sys,time,subprocess,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import carriage_run as cr
from study_yielding import Cooperative

TREAT=("native","copy","shift","gain")
FORMS=("known","novel")
CUTS=("self","true","opposite")


def root(out,i):
    assert i in (1,2,3)
    d=out/f"v2penstock{i}"
    assert d.resolve()==d and d.is_relative_to(out)
    return d


def evidence(src,out,i,arm):
    import carriage_read as c
    d=cr.location(out,i,arm)
    q=c.w.read(d/"exam.json")["proof"]
    assert q==c.w.read(d/"repeat.json")["proof"]and q["programs"]==c.scripts()
    net,ref=c.identify(src,out,i,arm,d)
    assert q["ref"]==ref
    return net,q,d


def contrast(net,letters):
    import torch
    tokens=torch.tensor([[0,1,3,2,k,3,1]for k in letters],device="cuda")
    x=net.embedding(tokens)*math.sqrt(net.d)
    cue,_=net.trace(x,tokens,net.trace.initial(len(tokens)))
    signal=cue[:,-1].double().cpu()
    dist=torch.pdist(signal)
    assert len(dist)==253 and torch.isfinite(signal).all()and dist.median()>1.e-9
    return float(dist.median())


def measure(clock,case,mode,views,labels,mask,tok,samples,reference,reverse,check):
    import carriage_read as c
    from carriage_read import s,w,r
    result={}
    for rows in r.ordered(samples,reverse):
        if rows[0]["part"]!=2:continue
        idx=r.key(rows)
        v=views[case][idx]
        first,st=s.answer(clock,mask,v["first"],None)
        orig=reference["free"][idx]
        if mode=="native":assert first==orig["first"]
        probe,off=r.inspect(clock,mask,v["first"])
        assert r.freeze(off)==first["start"]
        # Empty trace on the first owner question. Its eventual stop can change.
        origp=reference["probe"][idx]
        assert all(u[:4]==b[:4]for u,b in zip(probe,origp["inspect"],strict=True))
        if mode=="native":assert probe==origp["inspect"]
        response={}
        for lead in r.ordered(CUTS,reverse):
            state=st.clone() if lead=="self"else clock.advance(labels[idx][lead],off.clone())[1]
            previous=orig["self"]if lead=="self"else origp[lead]
            who,tail=s.answer(clock,mask,v["request"],state)
            stop,_=s.answer(clock,mask,v["cancel"],tail)
            if mode=="native":
                assert r.freeze(state)==previous["start"]and who==previous["worker"]and stop==previous["cancel"]
            response[lead]=dict(name=who,cancel=stop)
        assert first["end"]==r.freeze(st)and first["start"]==r.freeze(off)
        result[idx]=dict(first=first,inspect=probe,reply=response)
        check()
    assert set(result)=={"200","201","210","211"}
    return result


def child(src,out,i,phase):
    import carriage_read as c
    from carriage_read import torch,w,r
    start=time.monotonic()
    assert phase in ("exam","repeat")
    again=phase=="repeat"
    d=root(out,i)
    d.mkdir(exist_ok=True)
    def check():
        assert time.monotonic()-start<3600
        assert c.guard(out)<86
    check()
    tok,mask,letters,views,labels=c.make_views(c.split(src,out),i)
    with torch.no_grad():
        donor,q0,_=evidence(src,out,i,"before")
        transfer={k:v.detach().clone()for k,v in donor.trace.state_dict().items()}
        target=contrast(donor,letters)
        assert len(transfer)==7 and sum(v.numel()for v in transfer.values())==213504
        del donor
        net,q,orig=evidence(src,out,i,"after")
        checked=w.flat(net,net.trace)
        assert w.stamp(labels)==q["label"] and w.stamp(mask.tolist())==q["masks"]
        stable={k:v.detach().clone()for k,v in net.trace.state_dict().items()}
        base=contrast(net,letters)
        gain=target/base
        assert math.isfinite(gain)
        clock=c.Clock(net,"cuda")
        assert clock.proof==q["layout"]
        arch={}
        for case in FORMS:
            path=orig/(case+".json")
            assert w.stamp(views[case])==q["groups"][case]["views"]
            assert w.digest(path)==q["groups"][case]["library"]
            arch[case]=w.read(path)
        arms={}
        for mode in r.ordered(TREAT,again):
            net.trace.load_state_dict(transfer if mode in ("copy","shift")else stable)
            if mode=="gain":net.trace.send.weight.mul_(gain)
            if mode=="shift":net.trace.send.weight.copy_(net.trace.send.weight.roll(37,0))
            mark=w.flat(net.trace)
            assert w.flat(net,net.trace)==checked
            measured=contrast(net,letters)
            if mode=="gain":assert math.isclose(measured,target,rel_tol=1.e-5)
            cases={}
            for case in r.ordered(FORMS,again):
                data=c.c.balanced() if case=="known"else c.rb.full()
                cases[case]=measure(clock,case,mode,views,labels,mask,tok,data,arch[case],again,check)
            assert w.flat(net.trace)==mark
            arms[mode]=dict(trace=mark,scale=measured,cases=cases)
        assert math.isclose(arms["copy"]["scale"],arms["shift"]["scale"],rel_tol=1.e-5)
        assert len({v["trace"]for v in arms.values()})==4
        net.trace.load_state_dict(stable)
        assert w.flat(net)==q["ref"]["whole"]
    check()
    trial=dict(origin=w.stamp(q),base=w.stamp(q0),fixed=checked,writer=q["ref"]["whole"],seed=i,
               version=w.digest(Path(__file__)),programs=c.scripts(),ticks=clock.ticks,
               control=base,target=target,gain=gain,samples=arms)
    if again:assert w.read(d/"exam.json")["proof"]==trial
    data=d/(phase+".json")
    if data.is_file():assert w.read(data)["proof"]==trial
    else:c.s.note(data,dict(proof=trial,seconds=time.monotonic()-start))
    print("PENSTOCK",i,phase,w.stamp(trial),round(time.monotonic()-start,1),flush=True)


def run(src,out,i):
    cr.cache.split(src,out)
    for name in ("before","after"):
        assert (cr.location(out,i,name)/"repeat.json").is_file()
    path,mark=cr.cache.pin(out,"homeroom",i,"review")
    with Cooperative(path)as f:blob=f.read()
    cr.cache.verify(blob,mark)
    for phase in ("exam","repeat"):
        subprocess.run([sys.executable,"-I","-B",str(Path(__file__).resolve()),str(src),str(out),
                        str(i),phase],check=True,input=blob,timeout=3800)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    src,out=map(Path,sys.argv[1:3])
    assert src.resolve()==src and out.resolve()==out and src!=out
    if len(sys.argv)==4:run(src,out,int(sys.argv[3]))
    else:child(src,out,int(sys.argv[3]),sys.argv[4])
