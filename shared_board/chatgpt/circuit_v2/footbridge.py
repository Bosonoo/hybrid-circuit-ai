"""FOOTBRIDGE. Does a supervised connection from what was said change the next answer?
python -I -B footbridge.py INPUTS TRIALS 1 smoke mapped rotated average
python -I -B footbridge.py INPUTS TRIALS 1 all mapped rotated average

All calibration is offline. Save 24,608 modified coefficients, rebuild one frozen
writer from verified parents, then re-run unaltered inference in a fresh process.
A swapped trace is a separate, examiner-only causal intervention.
"""
from pathlib import Path
import sys,time,os,math,subprocess
sys.path.insert(0,str(Path(__file__).resolve().parent))
import inkveil as ink
from inkveil import study,m,o,VALUE
import footbridge_fit as teach

ARMS=teach.ARMS
STEPS=("smoke","again","exam","repeat")


def path(out,i,a):
    assert i in (1,2,3)and a in ARMS
    d=out/f"v2footbridge{i}"/a
    assert d.resolve()==d and d.is_relative_to(out)
    return d


class Input(study.Input):
    def __init__(self,a):
        super().__init__("named")
        self.change=a

    def location(self,out,i,kind):
        assert kind=="after"
        return path(out,i,self.change)


def code(r):
    original=r.scripts
    def scripts():
        files=("footbridge_fit","footbridge","inkveil","cabshift")
        return {**original(),**{v:r.w.digest(Path(__file__).with_name(v+".py"))for v in files}}
    return scripts


def contrasts(ids):
    """Use just practice utterances to find the distinct contacts."""
    labels=[]
    present=set()
    for station in o.t.LETTERS:
        changed=set()
        for text in study.visit.NEXT:
            for step in "adw":
                with_stop=ids(text.format(station,step))
                implied=ids(text.format("there",step))
                assert len(with_stop)==len(implied)
                j,=[j for j,(x,y)in enumerate(zip(with_stop,implied))if x!=y]
                present.add(implied[j])
                changed.add(with_stop[j])
        place,=changed
        assert list(ids(" "+station))==[place]
        labels.append(place)
    contact,=present
    assert list(ids(" there"))==[contact]
    return contact,labels


def learn(r,d,net,clock,ids,letters,mode):
    import book_cell
    import numpy as np
    torch,w=r.torch,r.w
    contact,labels=contrasts(ids)
    assert letters==o.t.stations(ids)
    rows,_,summary=ink.calibrate(clock,letters)
    assert summary["distinct"]==253
    drive=net.embedding.weight.detach()*math.sqrt(net.d)
    front=net.trace.contacts(book_cell.norm(drive)).float()
    pivot,values,measure=teach.teach(front.cpu().numpy(),rows.cpu().numpy(),drive.cpu().numpy(),
                                    contact,labels,mode)
    f=d/"parts.f32"
    raw=values.tobytes()
    if not f.exists():
        with f.open("xb")as stream:
            assert stream.write(raw)==len(raw)
            stream.flush()
            os.fsync(stream.fileno())
    assert f.read_bytes()==raw and len(raw)==4*teach.COUNT
    return dict(calibration=summary,mode=mode,piece=contact,station=labels,weights=w.digest(f),
                n=len(pivot),active=teach.COUNT,metrics=measure,reader=w.stamp(letters))


def restore(r,d,net,clock,ids,letters,fit):
    import book_cell
    import numpy as np
    w,torch=r.w,r.torch
    f=d/"parts.f32"
    assert w.digest(f)==fit["weights"]and f.stat().st_size==4*teach.COUNT
    values=np.frombuffer(f.read_bytes(),dtype="<f4").copy().reshape(teach.N,-1)
    assert np.isfinite(values).all()and np.abs(values).max()<=1.e4
    idx=fit["metrics"]["pivots"]
    assert sorted(set(idx))==sorted(idx)and len(idx)==teach.N and set(idx)<=set(range(teach.D))
    patch=torch.from_numpy(values).to(net.embedding.weight.device)
    trace=net.trace
    assert trace.send.bias is None
    p=teach.D
    trace.attend.weight[idx]=patch[:,:p]
    trace.attend.bias[idx]=patch[:,p]
    trace.send.weight[:,idx]=patch[:,p+1:].T
    # No other state is changed. Check the float32 response of the updated Pen.
    contact,labels=contrasts(ids)
    assert (contact,labels)==(fit["piece"],fit["station"])
    assert fit["reader"]==w.stamp(letters)
    rows,_,summary=ink.calibrate(clock,letters)
    assert summary==fit["calibration"]
    drive=net.embedding.weight.detach()*math.sqrt(net.d)
    front=trace.contacts(book_cell.norm(drive)).float()
    scores=trace.attend(front)[:,idx]
    margin=min(float(scores[contact].min()),-float(torch.cat((scores[:contact],scores[contact+1:])).max()))
    gain=1.+scores.tanh()
    assert margin>10. and (gain[contact]==2.).all()and int(gain.count_nonzero())==teach.N
    inferred=(rows[:,idx]*gain[contact])@trace.send.weight[:,idx].T
    correct=teach.objective((drive[labels]-drive[contact]).cpu().numpy(),fit["mode"])
    err=float(np.abs(inferred.cpu().numpy()-correct).max())
    assert err<.001
    return dict(gpu_margin=margin,gpu_error=err)


def parent(src,out,i,a):
    """No test answer is used for fitting. Verify the unchanged original first."""
    source=Input(a)
    t,r=study.install(source)
    w=r.w
    root=study.dest(out,i,"named")
    def paired(prefix):
        x,y=[w.read(root/f"{prefix}{phase}.json")["proof"]for phase in ("exam","repeat")]
        assert x==y
        return x
    main=paired("")
    original=paired("trips_")
    assert original["code"]==r.scripts()and original["trips"]==w.stamp(o.cases())
    assert original["fresh"]==w.stamp(study.visit.held())
    net,ref=r.identify(src,out,i,"after",root)
    assert ref==main["ref"]and w.flat(net)==ref["whole"]==original["writer"]
    assert sum(v.numel()for v in net.parameters())==52464160
    assert sum(v.numel()for g in net.initial(1)for v in g)==28197
    _,mask,letters,_,_=r.make_views(src,i)
    assert letters==original["alphabet"]and w.stamp(mask.tolist())==original["mask"]
    ids=r.blue.b.encoder(src)
    clock=r.Clock(net,"cuda")
    assert clock.proof==main["layout"]and tuple(clock.layout)==ink.LAYOUT
    d=path(out,i,a)
    d.mkdir(parents=True,exist_ok=True)
    r.scripts=code(r)
    f=d/"fit.json"
    if not f.exists():
        fit=learn(r,d,net,clock,ids,letters,a)
        inherited=w.read(root/"fit.json")["spec"]
        assert source.loaded==inherited["base_trace"]and w.stamp(inherited)==ref["spec"]
        assert w.flat(net)==ref["whole"]
        spec=dict(base_trace=source.loaded,course=inherited["course"],parent=ref,code=r.scripts(),
                  seed=i,source=w.stamp(original),mode=a)
        check=restore(r,d,net,clock,ids,letters,fit)
        saved=dict(spec=spec,part=fit,check=check,whole=w.flat(net))
        r.s.note(f,saved)
        assert w.read(f)==saved
    else:
        saved=w.read(f)
        spec=saved["spec"]
        assert spec["parent"]==ref and spec["seed"]==i and spec["code"]==r.scripts()
        assert spec["mode"]==saved["part"]["mode"]==a and spec["source"]==w.stamp(original)
        assert spec["base_trace"]==source.loaded
        assert restore(r,d,net,clock,ids,letters,saved["part"])==saved["check"]
    assert saved["whole"]==w.flat(net)!=ref["whole"]
    new=dict(ref,whole=saved["whole"],fit=w.digest(f),active=teach.COUNT,
             parent=ref["whole"],changed=saved["part"]["weights"],spec=w.stamp(spec))
    def built(x,y,j,kind,z):
        assert x==src and y==out and j==i and z==d and kind=="after"
        return net,new
    r.identify=built
    return (t,r),net,new,(mask,letters,ids),original


def pair(clock,mask,letters,ids,block,reverse):
    """Complete all free branches before crossing only 128 values."""
    from seafold_read import freeze,torch
    legs=o.t.seats()[2]
    questions=o.t.pack(ids,2)
    lines=[list(questions[j])for j,k in block]
    q=[[o.prompt(ids,form.format(o.label(legs[k][1]).lower()))for j,k in block]for form in o.ASK]
    assert all(p[j]==p[j^1]for p in q for j in range(12))
    values,_,state=o.reply(clock,mask,lines)
    mark=freeze(state)
    output={"first":values}
    for j in ((1,0)if reverse else (0,1)):
        output[o.FREE[j+1]]=o.reply(clock,mask,q[j],state.clone())[0]
    y=state.clone()
    y[:,VALUE]=state[:,VALUE].reshape(6,2,-1).flip(1).reshape(12,128)
    assert torch.equal(y[:,:-258],state[:,:-258])and torch.equal(y[:,-130:],state[:,-130:])
    for j in ((1,0)if reverse else (0,1)):
        output["swap"+str(j)]=o.reply(clock,mask,q[j],y.clone())[0]
    explicit=[o.prompt(ids,o.named(*legs[k][:2]))for j,k in block]
    output["live"]=o.reply(clock,mask,explicit,state.clone())[0]
    assert freeze(state)==mark
    return [dict(saved=freeze(state[j]),**{k:v[j]for k,v in output.items()})for j in range(12)]


def run(src,out,i,a,phase):
    from seafold_read import torch
    assert phase in STEPS
    start=time.monotonic()
    d=path(out,i,a)
    with torch.no_grad():
        import carriage_read as reader
        heat=[reader.guard(out)]
        both,net,ref,materials,original=parent(src,out,i,a)
        t,r=both
        w=r.w
        heat.append(r.guard(out))
        if phase in ("exam","repeat"):
            assert w.read(d/"smoke.json")["proof"]==w.read(d/"again.json")["proof"]
            study.examine(both,src,out,i,phase)
            assert w.flat(net)==ref["whole"]
            return
        mask,letters,ids=materials
        clock=r.Clock(net,"cuda")
        reverse=phase=="again"
        cases=o.cases()
        data=[None]*len(cases)
        starts=range(0,len(data),12)
        for j in (reversed(starts)if reverse else starts):
            chunk=cases[j:j+12]
            n=len(chunk)
            assert n in (6,12)
            block=chunk+chunk[:2]*((12-n)//2)
            data[j:j+n]=pair(clock,mask,letters,ids,block,reverse)[:n]
            heat.append(r.guard(out))
            assert time.monotonic()-start<7200 and max(heat)<86
        assert torch.cuda.max_memory_allocated()<=t.k.LIMIT
        assert w.flat(net)==ref["whole"]and all(data)
        proof=dict(ref=ref,seed=i,arm=a,alphabet=letters,layout=clock.proof,records=data,ticks=clock.ticks,
                   code=r.scripts(),source=w.stamp(original),cases=w.stamp(cases),mask=w.stamp(mask.tolist()))
        if reverse:assert proof==w.read(d/"smoke.json")["proof"]
        r.s.note(d/(phase+".json"),dict(proof=proof,seconds=time.monotonic()-start,
                    heat=max(heat),peak=torch.cuda.max_memory_allocated()))
        print("FOOTBRIDGE",i,a,phase,clock.ticks,w.stamp(proof),round(time.monotonic()-start,2),flush=True)


def dispatch(src,out,i,mode,arms):
    m.split(src,out)
    assert arms and set(arms)<=set(ARMS)
    steps={"all":STEPS,"smoke":STEPS[:2],"full":STEPS[2:]}[mode]
    data=m.inputs(out,i,"combined")
    for step in steps:
        for a in arms:
            d=path(out,i,a)
            file=d/(("trips_"if step in ("exam","repeat")else "")+step+".json")
            if file.is_file():
                print("kept",a,step,flush=True)
                continue
            args=[sys.executable,"-I","-B",str(Path(__file__).resolve()),str(src),str(out),str(i),"child",a,step]
            subprocess.run(args,input=data,check=True,timeout=7500)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    src,out=map(Path,sys.argv[1:3])
    assert src.resolve()==src and out.resolve()==out==Path(os.environ["CIRCUIT_V2_HOME"])
    i=int(sys.argv[3])
    if sys.argv[4]=="child":run(src,out,i,sys.argv[5],sys.argv[6])
    else:dispatch(src,out,i,sys.argv[4],sys.argv[5:])
