"""CROSSSEAT. Combine only observed activation from the 300 original practice prefixes."""
from pathlib import Path
import sys,time,torch,shutil,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ringread_run as rr
from ringread_run import r,c
from test_crossseat_public import decks,recipes,STEPS,ORDER


def place(home,i,a):
    assert i in (1,2,3)and a in c.MODES
    return home/f"v2crossseat{i}"/a


def order_by_activity(matrix):
    u=matrix.double()
    u=u-u.mean(0)
    denom=u.square().sum(0).clamp_min(1.e-24)
    terms=[]
    for col in (0,1):
        z=torch.tensor([row[col]for row in c.deck()[0]])
        fitted=torch.zeros_like(denom)
        for j in range(23):
            same=u[z==j]
            fitted+=len(same)*same.mean(0).square()
        terms.append(fitted/denom)
    difference=(terms[0]-terms[1]).tolist()
    return sorted(range(len(difference)),key=lambda x:(-difference[x],x))


def masks(hidden,gru):
    n=64 if gru else 128
    assert hidden.shape==(300,n)
    out={}
    for name,part in (("random",random.Random(ORDER).sample(range(n),n)),("calibrated",order_by_activity(hidden))):
        v=torch.zeros(n,dtype=torch.bool)
        v[part[:n//2]]=True
        out[name]=v
        out["flip_"+name]=~v
    if not gru:
        for name,a,b in (("first",1,1),("second",0,0),("both",1,0)):
            out[name]=torch.tensor([a,b,1,0],dtype=torch.bool).repeat_interleave(32)
            out["flip_"+name]=torch.tensor([a,b,0,1],dtype=torch.bool).repeat_interleave(32)
    assert sorted(out)==sorted(recipes(gru))
    return out


def apply(net,memory,signal,gru):
    rows=(memory,)if gru else memory.split(32,dim=1)
    feed=rr.combine(rows,gru)
    z,state=net(signal,feed)
    assert torch.isfinite(z).all()
    m=z.topk(2,dim=-1)
    return torch.where(m.values[:,0]-m.values[:,1]>1.e-6,m.indices[:,0],23)


@torch.no_grad()
def measure(net,xs,gru,fit,step,i,a,back):
    net.eval()
    z,_=net(xs[0])
    assert rr.code(z)==fit[step//25]["practice_answers"]
    _,state=net(xs[0][:,:2])
    hidden=torch.cat(rr.split(state,gru),1)
    m=masks(hidden,gru)
    signal=xs[0][:,2:]
    assert torch.all(signal==47)
    preserve=apply(net,hidden,signal,gru)
    assert c.code(preserve.tolist())==rr.code(z)
    recipient=apply(net,torch.zeros_like(hidden[:1]),signal[:1],gru).item()
    rows=[]
    signs=[]
    for kind,part in sorted(m.items()):
        signs.append(dict(seed=i,arm=a,step=step,kind=kind,partition=bits(part)))
    for panel in ((2,1)if back else (1,2)):
        z,_=net(xs[panel])
        ordinary=rr.code(z)
        if panel==1:assert ordinary==fit[step//25]["monitor_answers"]
        letters=ordinary.replace(".","")
        cards=decks(panel)
        queries=len(cards)
        pairs=[(left,right)for _,_,batch in cards for left,right,_,_ in batch]
        x,y=torch.tensor(pairs,dtype=torch.long).T
        codes={"left":preserve[x],"right":preserve[y],"blank":torch.full_like(x,recipient)}
        for tag,v in (reversed(list(m.items()))if back else m.items()):
            chunks=[]
            for start in range(0,len(x),512):
                sel=slice(start,start+512)
                mixed=torch.where(v[None,:],hidden[x[sel]],hidden[y[sel]])
                cmd=signal[:1].expand(len(mixed),1)
                chunks.append(apply(net,mixed,cmd,gru))
            codes[tag]=torch.cat(chunks)
        for tag,output in sorted(codes.items()):
            raw=output.tolist()
            base=0
            for j,(seat,gold,donors)in enumerate(cards):
                v=raw[base:base+len(donors)]
                base+=len(v)
                vals=c.code(v)
                rows.append(dict(seed=i,arm=a,step=step,panel=panel,kind=tag,case=j,ordinary=letters[j],answers=vals))
            assert base==len(x) and queries==len(letters)
    rows.sort(key=lambda v:(v["panel"],v["kind"],v["case"]))
    return signs,rows


def bits(v):
    z="".join("a"if b else"b"for b in v)
    return ".".join(z[j:j+16]for j in range(0,len(z),16))


def run(home,i,a,phase):
    t0=time.monotonic()
    assert shutil.disk_usage(home).free>17*2**30
    base=r.site(home,i,a)
    fit=r.read(base/"fit.json")
    final=r.read(base/"check.json")
    cfg,net,opt,xs,ys=r.make(i,a)
    assert cfg==fit["config"]==final["config"]and final["original"]==r.sha(base/"fit.json")
    assert final["result"]==c.measure(fit["curve"],final["exam"]["reserved"])
    d=place(home,i,a)
    d.mkdir(parents=True,exist_ok=True)
    dest=d/f"{phase}.json"
    code={k:r.sha(Path(__file__).with_name(k+".py"))for k in ("crossseat_run","test_crossseat_public","ringread_run")}
    if dest.exists():
        assert r.read(dest)["proof"]["code"]==code
        return
    back=phase=="repeat"
    blocks=[]
    for j in (reversed(STEPS)if back else STEPS):
        saved=r.restore(base,cfg,net,opt,j)
        row=fit["curve"][j//25]
        assert row==saved["curve"][-1]and r.same(net,xs,ys,j,row)
        if j==c.TOTAL:assert r.assess(net,xs[2],ys[2],"reserved")==final["exam"]
        bits0,data=measure(net,xs,cfg["model"]=="gru",fit["curve"],j,i,a,back)
        blocks.append(dict(step=j,model=row["model"],masks=bits0,data=data))
    blocks.sort(key=lambda z:z["step"])
    proof=dict(seed=i,arm=a,source=r.sha(base/"check.json"),code=code,blocks=blocks)
    if back:assert r.read(d/"exam.json")["proof"]==proof
    r.save(dest,dict(proof=proof,seconds=time.monotonic()-t0))
    print("CROSSSEAT",i,a,phase,len(blocks),round(time.monotonic()-t0,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert sys.argv[2]in ("exam","repeat")
    for z in sys.argv[3:]:
        i,a=z.split("/")
        run(Path(sys.argv[1]),int(i),a,sys.argv[2])
