"""SPAREKEY. Paired replay on current messages, measuring interference at the same addresses."""
from pathlib import Path
import sys,time,shutil,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import billfoldr_run as base
import sparekey_cell as local
from billfoldr_run import c,fit,DECK,torch,pin,fingerprint,read,save,order,sha,yes,decode,direct,intended,rows
from sparekey_cell import SHAPES,memory

ROOT="v2sparekey28"

def folder(h,i):
    d=h/ROOT/str(i)
    assert h.is_dir()and d.resolve()==d and i in (1,2,3)
    assert not any((p/".git").exists()for p in (d,*d.parents))
    return d


def check(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<512*2**20


def code():
    return dict(previous=pin(base.code()),cell=sha(Path(local.__file__)),run=sha(Path(__file__)))


def trace(stack,block,shape):
    floor,layer,s,net=stack
    def turn(state,lines,spot):
        b,old=state
        seen=s.lines(lines)
        rule=shape
        u,info=local.step(floor,layer,net,b,seen,old,rule)
        after=u[0]
        assert torch.isfinite(after).all()and after.abs().max()<=1.
        assert torch.all(info[-1].sum(2)<=1.00001)
        return (after,u[3]),u,info
    zero=floor.initial(len(block))
    opening,_,start=turn((zero,memory.cell.inherited.empty(zero)),[z[5]for z in block],"opening")
    pre,_,record=turn(opening,[z[8]["split"][0]for z in block],"demo")
    assert all(torch.equal(v,v[::2].repeat_interleave(2,0))for v in pre)
    before=fingerprint(pre)
    q=[z[8]["split"][1]for z in block]
    after,at,obs=turn(pre,q,"question")
    later,answer,_=turn(after,[z[7]for z in block],"later")
    assert before==fingerprint(pre)
    roles=[z[6][0]for z in block]
    other=[z[6][1]for z in block]
    raw=yes(s,decode(s,obs[3]),roles)
    current=yes(s,decode(s,at[1][0]),roles).all(1)
    delivered=yes(s,decode(s,answer[1][0]),other)[:,2]
    readable=direct(floor,s,pre[0],roles)
    # Change only the stored matrix. Question and other states belong to the recipient.
    donor=memory.query(floor,pre[0][torch.arange(len(block))^2],s.lines(q),at[-1][1].softmax(1))
    moved=yes(s,decode(s,donor),other).all(1)
    u=record[-1]
    truth=intended(block,u)
    true=(u*truth).sum((1,2))
    off=(u*(1.-truth.sum(2,True))).sum((1,2))
    target=(u*(truth.sum(2,True)-truth)).sum((1,2))
    assert torch.allclose(true+off+target,u.sum((1,2)),atol=1.e-5)
    mass=start[-1].sum((1,2))
    fields=dict(tool=raw[:,0],holder=raw[:,1],place=raw[:,2],triple=raw.all(1),donor=moved,
           old_holder=readable[:,1],old_place=readable[:,2],later=delivered,live=current,opened=at[-1][5][:,0]>0)
    details=dict(prefix=mass,good=true,off=off,wrong=target)
    # Retrospective counts only, after all decisions. No word identity enters scale().
    marks=torch.zeros_like(u[:,:,0],dtype=torch.bool)
    for k,z in enumerate(block):
        for j,w in enumerate(re.findall("[a-z]+",z[-1]["split"][0].lower())):
            marks[k,j]=w=="the"
    extra=(u.sum(2)>.5)&~truth.any(2)
    fields.update(additional=extra.sum(1),article=(extra&marks).sum(1))
    result=[dict(j=z[0]*4+z[2]*2+z[3],shape=shape,deck="fresh"if z[0]>=12 else "seen",
           **{k:int(v[n])for k,v in fields.items()},**{k:round(float(v[n])*1000000)for k,v in details.items()})
           for n,z in enumerate(block)]
    return dict(pre=before,post=fingerprint(later),items=result)


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")and c.validate()==DECK
    begin=time.monotonic()
    d=folder(h,i);d.mkdir(exist_ok=True,parents=True)
    check(h,begin)
    past=base.folder(h,i)
    x,y=(read(past/f"{v}.json")for v in ("exam","repeat"))
    r,=[t for t in rows("runs","billfoldr")if t["seed"]==i]
    assert x["proof"]==y["proof"]and x["stamp"]==y["stamp"]==pin(x["proof"])==r["exam"]
    assert sha(past/"repeat.json")==r["repeat"]and x["proof"]["cfg"]["code"]==base.code()
    resources=fit.source(h,out,i)
    net,saved=fit.load(h,i,"guide")
    previous,=[v for v in rows("runs","billfold")if v["seed"]==i]
    assert r["ref"]==pin(previous)and pin(resources[-1])==previous["source"]
    assert saved["mark"]["file"]==r["model"]
    cfg=dict(seed=i,ref=pin(r),code=code(),model=r["model"],version=str(torch.__version__))
    loc=d/f"{phase}.json"
    if loc.exists():
        old=read(loc)
        assert pin(old["proof"])==old["stamp"]and old["proof"]["cfg"]==cfg
        return
    stack=(*resources[:3],net)
    tasks=[(m,j)for m in SHAPES for j in range(0,96,24)]
    outcome={}
    for m,j in order(tasks,phase=="repeat"):
        outcome[m,j]=trace(stack,c.deck()[j:j+24],m)
        if j==0:check(h,begin)
    for j in range(0,96,24):
        u,v=(outcome[s,j]for s in ("conflict","sham"))
        assert u["pre"]==v["pre"]and u["post"]==v["post"]
        for a,b in zip(u["items"],v["items"],strict=True):
            assert all(a[k]==b[k]for k in a if k!="shape")
    proof=dict(cfg=cfg,results=[outcome[q]for q in tasks])
    if phase=="repeat":assert proof==read(d/"exam.json")["proof"]
    stamp=pin(proof)
    check(h,begin)
    save(loc,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-begin))
    print("SPAREKEY",phase,i,stamp[:12],round(time.monotonic()-begin,2),flush=True)


if __name__=="__main__":
    fit.setup()
    for k in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(k),sys.argv[3])
