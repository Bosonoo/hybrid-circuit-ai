"""BILLFOLDR. Separate deposit shape from timing and supplied associations."""
from pathlib import Path
import sys,time,shutil,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import billfold_run as base
import billfoldr_cell as local
from billfold_run import c,fit,DECK,torch,pin,fingerprint,read,save,order,sha,yes,decode,direct
from loom_counts import rows
from billfoldr_cell import memory,SHAPES

TIMES=("always","opening","demo")
LABELLED=("known_soft","boost","spill","ideal")
TESTS=tuple((m,k)for m in SHAPES for k in TIMES)+tuple((m,"examiner")for m in LABELLED)
ROOT="v2billfoldr28"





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


def intended(block,link):
    # Used only in measurement and the four named examiner controls.
    teacher=torch.zeros_like(link)
    for k,z in enumerate(block):
        words=re.findall("[a-z]+",z[-1]["split"][0].lower())
        for n in (0,1):
            s=words.index(c.ANCHORS[z[1][n^z[2]]])
            t=words.index(c.OBJECTS[z[1][n]])
            assert 1<=s-t<=6
            teacher[k,s,t]=1.
    assert teacher.sum()==2*len(block)
    return teacher


def adjust(truth,p,condition):
    other=1.-truth.sum(-1,True)
    if condition=="known_soft":return truth*p
    if condition=="boost":return truth+p*other
    if condition=="spill":return p*other
    assert condition=="ideal"
    return truth


def trace(stack,block,shape,timing):
    floor,layer,s,net=stack
    def turn(state,lines,spot):
        b,old=state
        seen=s.lines(lines)
        rule="soft"if timing=="examiner"else (shape if timing in ("always",spot)else "none")
        u,info=local.step(floor,layer,net,b,seen,old,rule)
        after=u[0]
        if spot=="demo"and timing=="examiner":
            prob=adjust(intended(block,info[-1]),info[-1],shape)
            after=memory.deposit(info[0],seen,prob)
            info=(*info[:-1],prob)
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
    result=[dict(j=z[0]*4+z[2]*2+z[3],shape=shape,timing=timing,deck="fresh"if z[0]>=12 else "seen",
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
    r,=[t for t in rows("runs","billfold")if t["seed"]==i]
    assert x["proof"]==y["proof"]and x["stamp"]==y["stamp"]==pin(x["proof"])==r["exam"]
    assert sha(past/"repeat.json")==r["repeat"]and x["proof"]["cfg"]["code"]==base.code()
    resources=fit.source(h,out,i)
    net,saved=fit.load(h,i,"guide")
    assert saved["mark"]["file"]==r["model"]and pin(resources[-1])==r["source"]
    cfg=dict(seed=i,ref=pin(r),code=code(),model=r["model"],version=str(torch.__version__))
    loc=d/f"{phase}.json"
    if loc.exists():
        old=read(loc)
        assert pin(old["proof"])==old["stamp"]and old["proof"]["cfg"]==cfg
        return
    stack=(*resources[:3],net)
    tasks=[(m,k,j)for m,k in TESTS for j in range(0,96,24)]
    outcome={}
    for m,k,j in order(tasks,phase=="repeat"):
        outcome[m,k,j]=trace(stack,c.deck()[j:j+24],m,k)
        if j==0:check(h,begin)
    proof=dict(cfg=cfg,results=[outcome[q]for q in tasks])
    if phase=="repeat":assert proof==read(d/"exam.json")["proof"]
    stamp=pin(proof)
    check(h,begin)
    save(loc,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-begin))
    print("BILLFOLDR",phase,i,stamp[:12],round(time.monotonic()-begin,2),flush=True)


if __name__=="__main__":
    fit.setup()
    for k in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(k),sys.argv[3])
