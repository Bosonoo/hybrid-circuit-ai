"""MIDLINE. Apply the unmodified CARRIAGE lesson to other verified initial weights.

PY -I -B midline.py INPUTS TRIALS 1 reset pre fit exam repeat
PY -I -B midline.py INPUTS TRIALS 2 combined pre fit exam repeat
PY -I -B midline.py INPUTS TRIALS 3 anchor pre fit exam repeat

Optional duplicate base directory via MIDLINE_COPY after a verified full copy.
No user state, hidden station, new examiner rule or new learned parameter.
"""
import sys,subprocess,time,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import carriage_run as base
from study_buffer import pin,verify,mirror,local_wire,SIZE,JOBS,split
from study_yielding import Cooperative

ARMS=("reset","combined","anchor")
JOBS["wayfarer"]=()


def destination(out,i,a):
    assert a in ARMS and i in (1,2,3)
    d=out/f"v2midline{i}"/a
    assert d.resolve()==d and d.is_relative_to(out)
    return d


def prior(out,i,a):
    if a=="reset":
        import homeroom_pack as parent
        group,branch="homeroom","review"
    else:
        import wayfarer_pack as parent
        group,branch="wayfarer",a
    f,h=pin(out,group,i,branch)
    assert f.parent.parent==out/f"v2{group}{i}"and f.name=="writer.f32"
    assert f.parent.name==branch or f.parent.name.startswith(f"leased_{branch}_")
    return parent,branch,f,h


def inputs(out,i,a):
    _,_,f,h=prior(out,i,a)
    if "MIDLINE_COPY"in os.environ and a!="reset":
        import study_twin as twin
        other=Path(os.environ["MIDLINE_COPY"])
        twin.valid(out,other)
        data=twin.twin(out,other,f)
    else:
        with Cooperative(f)as read:data=read.read()
    verify(data,h)
    return data


class Input:
    """Study-local input and output adapter for the original train and read functions."""
    COURSES=base.COURSES
    PANEL=base.PANEL
    def __init__(self,a):
        assert a in ARMS
        self.a=a
        self.loaded=None

    def location(self,out,i,kind):
        assert kind=="after"
        return destination(out,i,self.a)

    def writer(self,src,out,i,kind):
        from worldschool_train import w
        import worldschool_train as train
        parent,branch,f,h=prior(out,i,self.a)
        data=sys.stdin.buffer.read(SIZE+1)
        verify(data,h)
        folder=mirror(out,f,data)/f.parent.relative_to(out)
        doc=parent.verify(folder,i,branch)
        assert doc["whole"]==h and doc["seed"]==i
        prior_fit=w.read(folder/"fit.json")
        assert prior_fit["whole"]==h and prior_fit["end"]==32000 and len(prior_fit["tape"])==10
        assert prior_fit["tape"]==w.read(folder/"pre.json")["tape"]
        # Prior endpoint is frozen. Require both earlier exams without feeding their results to the learner.
        left,right=[w.read(folder/(n+".json"))["proof"] for n in ("exam","repeat")]
        assert left==right and left["ref"]["whole"]==h and left["ref"]["parent"]==w.PARENTS[i-1]
        net,part,_=train.base(split(src,out),i)
        assert w.flat(net)==w.PARENTS[i-1]
        trace={k:v.detach().clone()for k,v in net.trace.state_dict().items()}
        assert len(trace)==7 and sum(v.numel()for v in trace.values())==213504
        initial=w.flat(net.trace)
        original=w.load_flat
        try:
            local_wire(w,f,data)
            w.load_flat(f,net,w.AMOUNT,h)
        finally:w.load_flat=original
        assert w.flat(net)==h
        rest=w.flat(net,part)
        outside=w.flat(net,net.trace)
        trained=w.flat(net.trace)
        assert initial!=trained
        if self.a=="reset":net.trace.load_state_dict(trace)
        assert outside==w.flat(net,net.trace)and rest==w.flat(net,part)
        assert w.flat(net.trace)==(initial if self.a=="reset"else trained)
        assert sum(p.numel()for p in net.parameters()if p.requires_grad)==w.CHANGE
        assert sum(p.numel()for p in net.parameters())==w.AMOUNT
        assert sum(v.numel()for g in net.initial(1)for v in g)==28197
        assert all(p.requires_grad and p.is_cuda for p in net.trace.parameters())
        prepared=w.flat(net)
        assert (prepared!=h)==(self.a=="reset")
        self.loaded=dict(variant=self.a,base=h,prepared=prepared,unaffected=outside,learned=trained,
                         opening=initial,trace=w.flat(net.trace),receipt=w.digest(folder/"return.json"),
                         original=w.PARENTS[i-1],branch=branch)
        assert kind=="after"
        return net,part,rest,prepared


def install(adapter):
    """Install only in a fresh process. All original model computation is retained."""
    import carriage_train as t
    import carriage_read as r
    w=r.w
    assert t.sources is base and r.sources is base
    t.sources=r.sources=adapter
    saved=(t.scripts,r.scripts,t.metadata)
    def code():
        names=("midline","wayfarer_pack","homeroom_pack","wayfarer_words","wayfarer_read")
        return {v:w.digest(Path(__file__).with_name(v+".py"))for v in names}
    def metadata(*args):
        cfg=saved[2](*args)
        assert adapter.loaded is not None and cfg["source"]==adapter.loaded["prepared"]
        cfg["base_trace"]=adapter.loaded
        return cfg
    t.scripts=lambda:{**saved[0](),**code()}
    r.scripts=lambda:{**saved[1](),**code()}
    t.metadata=metadata
    return t,r


def forms(study,src,out,i,phase):
    t,r=study
    from carriage_read import torch,w,prev
    import wayfarer_read as way
    d=t.sources.location(out,i,"after")
    fresh=[]
    orig=r.identify
    def record(*args):
        net,ref=orig(*args)
        assert not fresh
        fresh.append((net,ref))
        return net,ref
    r.identify=record
    start=time.monotonic()
    with torch.no_grad():
        r.run(src,out,i,"after",phase)
        main=w.read(d/(phase+".json"))["proof"]
        assert main["programs"]==r.scripts()
        file=d/("forms_"+phase+".json")
        if not file.exists():
            if not fresh:record(src,out,i,"after",d)
            (net,ref),=fresh
            assert main["ref"]==ref and w.read(d/"fit.json")["spec"]["base_trace"]==r.sources.loaded
            _,mask,letters,_,_=r.make_views(src,i)
            ids=r.blue.b.encoder(src)
            test=list(way.queries(ids))
            if phase=="repeat":test.reverse()
            clock=r.Clock(net,"cuda")
            assert clock.proof==main["layout"]
            gold=[letters[v]for v in r.t.labels("decay")[2]]
            panels=dict(main["panels"])
            assert set(panels)==set("0123")
            for key,prompt in test:
                q=prev.tr.reply(clock,prompt,mask)
                row=dict(reply=q,question=r.t.c.seal(prompt),score=prev.tr.test(q,gold))
                if key in panels:assert panels[key]==row
                panels[key]=row
            result=dict(proof=w.stamp(main),panels=panels,whole=w.flat(net),pairs=way.score(panels,letters))
            assert result["whole"]==ref["whole"]
            if phase=="repeat":assert result==w.read(d/"forms_exam.json")
            assert time.monotonic()-start<7200
            assert torch.cuda.max_memory_allocated()<=t.k.LIMIT and r.guard(out)<86
            r.s.note(file,result)
        result=w.read(file)
        assert result["proof"]==w.stamp(main)and result["whole"]==main["ref"]["whole"]
        if phase=="repeat":assert result==w.read(d/"forms_exam.json")
        print("MIDLINE",i,t.sources.a,phase,[s["correct"]for s in result["pairs"]],flush=True)


def run(src,out,i,a,stages):
    assert stages and set(stages)<=set(base.PHASES)
    raw=inputs(out,i,a)
    for phase in stages:
        path=Path(__file__).resolve()
        args=[sys.executable,"-I","-B",str(path),str(src),str(out),str(i),a,"single",phase]
        subprocess.run(args,input=raw,check=True,timeout=7200 if phase in ("exam","repeat")else 28800)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    src,out=map(Path,sys.argv[1:3])
    assert src.resolve()==src and out.resolve()==out and out==Path(os.environ["CIRCUIT_V2_HOME"])
    split(src,out)
    i,a=int(sys.argv[3]),sys.argv[4]
    directory=destination(out,i,a)
    if sys.argv[5]=="single":
        assert len(sys.argv)==7 and sys.argv[6]in base.PHASES
        adapter=Input(a)
        study=install(adapter)
        phase=sys.argv[6]
        if phase in ("exam","repeat"):forms(study,src,out,i,phase)
        else:study[0].run(src,out,i,"after",phase)
    else:run(src,out,i,a,sys.argv[5:])
