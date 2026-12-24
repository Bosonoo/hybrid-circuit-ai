"""TWINHOLD. Compare local competition to unguided slowing and smoothing."""
from pathlib import Path
import sys,os,time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twinhold_cell as cell
import twinhold_forms as cases
import twinaskr_run as old
from twinaskr_run import prior,f,w,live,code,stamp,reconstruct,stamp_from_bytes

ARMS=prior.ARMS+cell.ARMS


def site(h,i):return h/f"v2twinhold{i}"


def scripts():
    return {**old.scripts(),**{k:w.digest(Path(__file__).with_name(k+".py"))
        for k in ("twinhold_forms","twinhold_cell","twinhold_run")}}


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


@torch.no_grad()
def trace(m,x,a):
    def direct(z):
        return torch.cat([m(t)for t in z.split(128)])
    pre=x.clone()
    pre[:,2:]=0
    reduced=direct(pre)
    after=direct(x)
    assert after.isfinite().all()and reduced.isfinite().all()
    d={"before":reduced.tolist(),"after":after.tolist()}
    if a in cell.ARMS:
        other=torch.cat([m(t,"swap")for t in x.split(128)])
        assert other.isfinite().all()
        if a=="shared":assert torch.equal(after,other)
        d["swap"]=other.tolist()
    return d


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
    c=old.cell.old
    tests=c.panel()
    former=old.cell.new()
    held=list(cases.cards())
    assert len({q[3].lower()for q in held})==len(held)==2560
    assert not {q[3].lower()for q in held}&{q[3].lower()for q in tests+former}
    courses,ids,_=c.make(i,tests)
    train=courses["joint"]
    assert not {tuple(b)for a,_ in train for b in c.clauses(a)}&{
            tuple(b)for v in held for b in c.clauses(v[3])[1:]}
    assert all(c.c.old.valid(v[3])and len(c.clauses(v[3]))==3 for v in held)
    labels=torch.tensor([v[1]for v in train])
    z,x,previous,more=(live.encode([u[k]for u in data])
        for k,data in [(0,train),(3,tests),(3,former),(3,held)])
    assert prev["items"]==code(tests) and prev["courses"]["joint"]["practice"]==code(train)
    assert prev["courses"]["joint"]["image"]==stamp(z.numpy()) and prev["index"]==stamp(ids.numpy())
    assert prev["labels"]==stamp(labels.numpy()) and stamp(x.numpy())==prev["test"]
    assert more[:,3:].sum()==0 and more[:,:3].any(-1).all()
    masked=[(a,b,(lab+1)%3,d,k)for a,b,lab,d,k in held]
    assert torch.equal(live.encode([q[3]for q in masked]),more)
    verification=cell.check(i,more[::25])
    proof=dict(seed=i,scripts=scripts(),prior=w.digest(src/"fit.json"),version=str(torch.__version__),
        old=code(tests+former),new=code(held),panel=stamp(more.numpy()),initial=verification,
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
        decisions=f.judge(m,x)["winners"]+f.judge(m,previous)["winners"]
        if a in prior.ARMS:
            original=w.read(old.site(h,i)/(a+".json"))
            assert decisions==original["original"]["winners"]+original["extra"]["winners"]
        study=trace(m,more,a)
        assert [max(range(3),key=q.__getitem__)for q in study["after"]]==f.judge(m,more)["winners"]
        if check:continue
        file=f.save(dest/(a+".f32"),f.weights(m),again)
        if a in prior.ARMS:assert file==prev["runs"]["joint_"+a]["finish"]
        blob=f.save(dest/(a+".json"),f.raw_json(dict(earlier=decisions,fresh=study,steps=updates)),again)
        proof["runs"][a]=dict(start=before,n=m.n,after=file,record=blob)
        times[a]=time.monotonic()-tick
        print("TWINHOLD",i,a,phase,len(updates),round(times[a],2),flush=True)
    if check:
        print("TWINHOLD fixture",i,verification,proof["new"],flush=True)
        return
    if again:assert proof==w.read(dest/"fit.json")["proof"]
    file=dest/(phase+".json")
    if file.exists():assert proof==w.read(file)["proof"]
    else:w.write(file,dict(proof=proof,times=times,seconds=time.monotonic()-start))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
