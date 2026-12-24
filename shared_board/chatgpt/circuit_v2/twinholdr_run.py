"""TWINHOLDR. Identical exposures with changed clause relationships."""
from pathlib import Path
import sys,os,time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twinhold_run as base
from twinhold_run import w,live,f,stamp,code,stamp_from_bytes
import twinholdr_cases as c


def site(h,i):return h/f"v2twinholdr{i}"


def scripts():
    return {**base.scripts(),**{k:w.digest(Path(__file__).with_name(k+".py"))
             for k in ("twinholdr_cases","twinholdr_run")}}


def reference(site,i,k,z):
    model=live.create(i,k)if k in base.prior.ARMS else base.cell.Node(i,k)
    initial=stamp_from_bytes(f.weights(model))
    data=bytearray((site/(k+".f32")).read_bytes())
    assert z["start"]==initial and z["after"]==stamp_from_bytes(data)
    torch.nn.utils.vector_to_parameters(torch.frombuffer(data,dtype=torch.float32),model.parameters())
    assert f.weights(model)==data
    return model.eval(),initial,[]


def run(h,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize and h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert phase in ("check","fit","repeat")and i in (1,2,3)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    f.room(h)
    start=time.monotonic()
    check=phase=="check"
    rev=phase=="repeat"
    p=base.site(h,i)
    src=w.read(p/"fit.json")["proof"]
    assert src==w.read(p/"repeat.json")["proof"]and src["scripts"]==base.scripts()
    old=base.old.cell.old
    earlier=old.panel()
    prior,ids,changed=old.make(i,earlier)
    train,moved=c.courses(old,prior["joint"],changed)
    first=earlier+base.old.cell.new()+list(base.cases.cards())
    new=list(c.tests())
    assert len({s[3].lower()for s in new})==len(new)==5120
    assert not {s[3].lower()for s in new}&{s[3].lower()for s in first}
    assert len(first)==12440 and all(old.c.old.valid(t[3])for t in new)
    foreground={tuple(g)for q in new for g in (old.clauses(q[3])[1],old.clauses(q[3])[-1])}
    assert len(foreground)==128
    for rows in train.values():
        assert not {tuple(b) for a,_ in rows for b in old.clauses(a)}&foreground
    freq=torch.bincount(ids.flatten(),minlength=6144)
    assert (freq[moved]==5).all() and src["schedule"]==stamp(ids.numpy())
    y=torch.tensor([u[1]for u in prior["joint"]])
    tests=live.encode([z[3]for z in first+new])
    assert torch.equal(tests[-5120:-2560,:2],tests[-2560:,:2])
    assert torch.equal(tests[-5120:-2560,2],tests[-2560:,3])
    proof=dict(seed=i,scripts=scripts(),version=str(torch.__version__),parent=w.digest(p/"fit.json"),
          schedule=src["schedule"],changed=code(moved),targets=stamp(y.numpy()),prior=code(first),
          panel=c.sig(new),screen=stamp(tests.numpy()),inputs={},runs={})
    dest=site(h,i)
    if not check:dest.mkdir(exist_ok=True)
    times={}
    for course in (reversed(c.METHODS)if rev else c.METHODS):
        x=live.encode([u[0]for u in train[course]])
        if course=="original":assert stamp(x.numpy())==src["lessons"]
        total=sum((x[j:j+128].sum(1)*freq[j:j+128,None]).sum(0) for j in range(0,len(x),128))
        proof["inputs"][course]=dict(data=stamp(x.numpy()),words=code(train[course]),total=stamp(total.numpy()))
        for a in (reversed(c.READERS)if rev else c.READERS):
            t0=time.monotonic()
            z=src["runs"][a]
            tag=course+"_"+a
            if course=="original":
                model,before,steps=reference(p,i,a,z)
            elif a in base.prior.ARMS:
                model,before,steps=f.fit(i,a,x,y,ids,2 if check else 512)
            else:
                model,before,steps=base.fit(i,a,x,y,ids,check)
            assert before==z["start"]
            out=f.judge(model,tests)
            if course=="original":
                d=w.read(p/(a+".json"))
                assert w.digest(p/(a+".json"))==z["record"]
                assert out["winners"][:len(first)]==d["earlier"]+[
                    max(range(3),key=q.__getitem__)for q in d["fresh"]["after"]]
            if check:continue
            record=f.save(dest/(tag+".json"),f.raw_json(dict(**out,steps=steps)),rev)
            after=f.save(dest/(tag+".f32"),f.weights(model),rev)
            proof["runs"][tag]=dict(start=before,n=model.n,after=after,record=record)
            times[tag]=time.monotonic()-t0
            print("TWINHOLDR",i,phase,tag,len(steps),round(times[tag],2),flush=True)
        del x
    assert proof["inputs"]["revision"]["total"]==proof["inputs"]["repetition"]["total"]
    if check:
        print("TWINHOLDR fixture",i,proof["panel"],proof["inputs"]["revision"]["total"],flush=True)
        return
    if rev:assert proof==w.read(dest/"fit.json")["proof"]
    file=dest/(phase+".json")
    if file.exists():assert proof==w.read(file)["proof"]
    else:w.write(file,dict(proof=proof,times=times,seconds=time.monotonic()-start))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
