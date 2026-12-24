"""TWINASKR. Only the distribution of excitation and inhibition differs within new fits."""
from pathlib import Path
import sys,os,time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twinaskr_cell as cell
import twinask_run as prior
from twinask_run import f,w,live,code,stamp

ARMS=prior.ARMS+cell.ARMS


def site(h,i):return h/f"v2twinaskr{i}"


def scripts():
    return {**prior.files(),**{k:w.digest(Path(__file__).with_name(k+".py"))for k in ("twinaskr_cell","twinaskr_run")}}


def reconstruct(p,i,a,info,x):
    tag="joint_"+a
    z=info["runs"][tag]
    src=p/(tag+".f32")
    assert w.digest(src)==z["finish"]
    target=p/(tag+".json")
    assert w.digest(target)==z["body"]
    raw=bytearray(src.read_bytes())
    model=live.create(i,a)
    torch.nn.utils.vector_to_parameters(torch.frombuffer(raw,dtype=torch.float32),model.parameters())
    assert raw==f.weights(model)
    value=w.read(target)
    assert f.judge(model,x)=={k:value[k]for k in ("logits","prob","winners")}
    return model.eval(),z["start"],[]


def fit(i,a,x,y,ids,check):
    m=cell.Node(i,a)
    opt=torch.optim.Adam(m.parameters(),lr=f.RATE,foreach=False)
    before=stamp_from_bytes(f.weights(m))
    trace=[]
    for step,idx in enumerate(ids[:2 if check else f.STEPS],1):
        opt.zero_grad(set_to_none=True)
        score=m(x[idx])
        loss=torch.nn.functional.cross_entropy(score,y[idx])
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        trace.append([step,float(loss.detach()),float(norm)])
    return m.eval(),before,trace


def stamp_from_bytes(v):
    from hashlib import sha256
    return sha256(v).hexdigest()


def run(h,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize and h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert phase in ("check","fit","repeat") and 1<=i<=3
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    check=phase=="check"
    again=phase=="repeat"
    src=prior.site(h,i)
    prev=w.read(src/"fit.json")["proof"]
    assert prev==w.read(src/"repeat.json")["proof"] and prev["files"]==prior.files()
    f.room(h)
    start=time.monotonic()
    tests=cell.old.panel()
    held=cell.new()
    courses,ids,changed=cell.old.make(i,tests)
    train=courses["joint"]
    assert not {tuple(b)for a,_ in train for b in cell.old.clauses(a)}&{
            tuple(b)for v in held for b in cell.old.clauses(v[3])[1:]}
    labels=torch.tensor([v[1]for v in train])
    z,x,more=(live.encode([u[k]for u in data])for k,data in [(0,train),(3,tests),(3,held)])
    assert prev["items"]==code(tests) and prev["courses"]["joint"]["practice"]==code(train)
    assert prev["courses"]["joint"]["image"]==stamp(z.numpy()) and prev["index"]==stamp(ids.numpy())
    assert prev["labels"]==stamp(labels.numpy()) and stamp(x.numpy())==prev["test"]
    verification=cell.validate(i,more[::15])
    proof=dict(seed=i,scripts=scripts(),prior=w.digest(src/"fit.json"),version=str(torch.__version__),
        old=prev["items"],new=code(held),panel=stamp(more.numpy()),test=prev["test"],initial=verification,
        schedule=prev["index"],lessons=prev["courses"]["joint"]["image"],runs={})
    dest=site(h,i)
    if not check:dest.mkdir(exist_ok=True)
    times={}
    for a in (reversed(ARMS) if again else ARMS):
        tick=time.monotonic()
        if a in cell.ARMS:
            m,before,updates=fit(i,a,z,labels,ids,check)
            assert before==prev["runs"]["joint_ordered"]["start"]
        else:m,before,updates=reconstruct(src,i,a,prev,x)
        decisions=f.judge(m,x)
        extra=f.judge(m,more)
        if check:continue
        file=f.save(dest/(a+".f32"),f.weights(m),again)
        verified={}
        if a in prior.ARMS:assert file==prev["runs"]["joint_"+a]["finish"]
        else:
            with torch.no_grad():
                for kind in (("swapped","single")if a=="pooled"else ("swapped",)):
                    discrepancy=max(float((m(q)-m(q,kind)).abs().max()) for q in torch.cat([x,more]).split(128))
                    assert discrepancy<=1.e-5
                    verified[kind]=discrepancy
        blob=f.save(dest/(a+".json"),f.raw_json(dict(original=decisions,extra=extra,steps=updates)),again)
        proof["runs"][a]=dict(start=before,n=m.n,after=file,record=blob,checks=verified)
        times[a]=time.monotonic()-tick
        print("TWINASKR",i,a,phase,len(updates),round(times[a],2),flush=True)
    if check:
        print("TWINASKR fixture",i,verification,proof["new"],flush=True)
        return
    if again:assert proof==w.read(dest/"fit.json")["proof"]
    file=dest/(phase+".json")
    if file.exists():assert proof==w.read(file)["proof"]
    else:w.write(file,dict(proof=proof,times=times,seconds=time.monotonic()-start))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
