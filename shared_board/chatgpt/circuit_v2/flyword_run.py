"""FLYWORD. Score same-clock substitutions, using the original unmodified weights."""
from pathlib import Path
import sys,time,json
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flybind_exam as b
from flybind_exam import d,c,tr,old,seal,lib

ARMS=("full","private")
FORMS=("base","verb","join","both")
PANELS=("standard","spaced")


def script():
    return dict(reader=b.versions(),exam=seal(Path(__file__).read_bytes()))


def site(h,i):
    assert i in (1,2,3)
    return h/f"v2flyword{i}"


def source(h,i,a):
    p=b.directory(h,i,a)
    x,w=[json.loads((p/(k+".json")).read_bytes())["proof"]for k in ("exam","replay")]
    assert x==w and x["code"]==b.versions()and x["arm"]==a and x["seed"]==i
    return x,seal((p/"replay.json").read_bytes())


def replace(x,version):
    w=c.d.W
    out=x.clone()
    for q,r,flag in (("swapped","traded","verb"),("but","and","join")):
        where=x==w[q]
        assert (where.sum(0)==12).all()
        if version in (flag,"both"):out[where]=w[r]
    assert (out.ne(x).sum(0)==12*(int(version!="base")+int(version=="both"))).all()
    assert torch.equal(out==0,x==0)
    return out


def mark(w,y,dots):
    idx=torch.arange(w.shape[1])
    want=y[dots,idx]
    seen=w[dots,idx]
    allright=want.eq(seen).all(-1)
    proper=want[...,12:].eq(seen[...,12:]).all(-1)
    who=want[...,6:12].eq(seen[...,6:12]).all(-1)
    extra=((w!=y).any(-1)&y[...,15].bool())
    numbers=who.long()+proper.long()*2+allright.long()*4
    token=numbers[1:].reshape(12,8,12).transpose(0,1).reshape(8,-1)
    return [dict(errors="".join("abcdefgh"[i]for i in seq),
                opening=int(allright[0,j*12:j*12+12].sum()),
                extra=int(extra[:,j*12:j*12+12].sum()))for j,seq in enumerate(token.tolist())]


def inspect(view,reader,holder,arm,k,forms,base):
    x,y,t,end,dots=view
    assert seal(x)==base["seen"]and seal(y,t,end,dots)==base["judge"]
    outputs={}
    for u in forms:
        w=replace(x,u)
        z,h,v=b.read((w,),reader)
        rec=dict(seen=seal(w),charge=seal(z,h),levels=seal(v),
                  persons=seal(z[...,:12][w!=0]),empty=seal(z[...,:12][w==0]),
                  failures=mark(v,y,dots),out={})
        if u=="base":
            assert base["read"][k]["charge"]==rec["charge"]and base["read"][k]["levels"]==rec["levels"]
        for side in d.WORDS:
            drive=v if side=="bag"else b.swap(v)
            logits,s=holder.flow(drive)
            assert s.isfinite().all()and logits.isfinite().all()
            selected,fingerprint=b.choices(logits,dots,end)
            rec["out"][side]=dict(history=seal(s),answer=fingerprint,values=selected)
            if u=="base":
                assert rec["out"][side]==base["out"][k+"_slots_"+side]
        outputs[u]=rec
    if arm=="private":
        for key in ("persons","empty"):
            assert len({q[key]for q in outputs.values()})==1
    return outputs


@torch.no_grad()
def run(h,i,again):
    start=time.monotonic()
    holder,rel,_=old.history.load(h,i,"slots")
    root=site(h,i)
    root.mkdir(exist_ok=True)
    file=root/"exam.json"
    assert file.exists()==again and not(root/"replay.json").exists()
    if again:first=json.loads(file.read_bytes())["proof"]
    order=-1 if again else 1
    proof=dict(seed=i,code=script(),relay=rel["last"],setup={},data={})
    assert lib.digest(holder)==rel["last"]
    for a in ARMS[::order]:
        parent,ref=source(h,i,a)
        assert rel["last"]==parent["relays"]["slots"]
        proof["setup"][a]=dict(**parent["readers"],source=ref)
        for k in c.READERS[::order]:
            net,_=tr.load(h,i,k,a)
            assert lib.digest(net)==parent["readers"][k]
            for n in PANELS[::order]:
                label="_".join((a,k,n))
                rows=[]
                for j,view in enumerate(d.blocks(n)):
                    rows.append(inspect(view,net,holder,a,k,FORMS[::order],parent["tables"][n][j]))
                if again:assert first["data"][label]==rows
                proof["data"][label]=rows
                print("FLYWORD",i,a,k,n,round(time.monotonic()-start,2),flush=True)
            assert lib.digest(net)==parent["readers"][k]
    assert lib.digest(holder)==rel["last"]
    if again:assert proof==first
    lib.save(root/"replay.json"if again else file,dict(proof=proof,seconds=time.monotonic()-start))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert sys.argv[3]in ("exam","replay")
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]=="replay")
