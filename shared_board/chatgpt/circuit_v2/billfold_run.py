"""BILLFOLD. Audit per-contact policy readings and distinct examiner substitutions."""
from pathlib import Path
import sys,time,shutil,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import switchplate_run as earlier
import billfold_cell as cell
from billfold_cell import MODES,ARMS
from switchplate_run import pin,sha,read,save,order,fingerprint,torch,decode,yes,direct,active,fit,c,DECK

ROOT="v2billfold28"


def folder(h,i):
    d=h/ROOT/str(i)
    assert h.is_dir()and d.resolve()==d and i in (1,2,3)
    assert not any((p/".git").exists()for p in (d,*d.parents))
    return d


def check(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<512*2**20


def code():
    return dict(previous=pin(earlier.code()),cell=sha(Path(cell.__file__)),run=sha(Path(__file__)))


def contact(stack,lines,mode,previous=None):
    floor,layer,s,net=stack
    seen=s.lines(lines)
    if previous is None:
        bank=floor.initial(len(lines))
        subject=cell.cell.inherited.empty(bank)
    else:bank,subject=previous
    old=fingerprint((bank,subject))
    out,obs=cell.step(floor,layer,net,bank,seen,subject,mode)
    assert fingerprint((bank,subject))==old
    assert out[0].abs().max()<=1. and torch.isfinite(out[1][0]).all()
    return out,(out[0],out[3]),seen,obs


def exam_only(stack,block,records,seen,turn,query):
    # Called after policy histories have finished. Neither target nor state returns to them.
    floor,_,s,_=stack
    x,bank,inputs,info=records
    plain,edges=info[:2]
    practice=torch.zeros_like(edges)
    wanted=torch.zeros_like(turn[-1][1])
    tok=lambda z:re.findall("[a-z]+",z.lower())
    for k,item in enumerate(block):
        a,b=item[-1]["split"]
        effect=c.ANCHORS[item[1][item[3]]]
        assert effect in tok(b)and tok(b).count(effect)==1
        wanted[k,tok(b).index(effect)]=1.
        count=0
        for pos in item[1]:
            j=tok(a).index(c.OBJECTS[pos])
            t=tok(a).index(c.ANCHORS[item[1][item[2]^item[1].index(pos)]])
            assert 1<=t-j<=6
            practice[k,t,j]=1.
            count+=1
        assert count==2
    prob=turn[-1][1].softmax(1)
    raw=cell.query(floor,bank[0],seen,prob)
    assert torch.equal(raw,query)
    ideal=cell.deposit(plain,inputs,practice)
    who=[z[6][0]for z in block]
    values={}
    for label,d in (("actual",bank[0]),("guided",ideal)):
        for name,q in (("self",prob),("known",wanted)):
            got=cell.query(floor,d,seen,q)
            ok=yes(s,decode(s,got),who)
            values[label+"_"+name]=ok.all(1)
            values[label+"_"+name+"_tool"]=ok[:,0]
    chosen=practice.sum(-1).bool()
    values["both_links"]=((edges.argmax(-1)==practice.argmax(-1))|~chosen).all(1)
    values["edge_ppm"]=((edges*practice).sum((1,2))*500000).round().long()
    values["wanted"]=prob.argmax(1).eq(wanted.argmax(1))
    return values


def trace(stack,block,panel,condition):
    floor,_,s,_=stack
    mode=condition if condition in MODES else "both"
    opening,pre,_,_=contact(stack,[z[5]for z in block],mode)
    assert all(torch.equal(q,q[::4].repeat_interleave(4,0))for q in pre)
    origin=active(opening)
    statements=[z[8][panel]for z in block]
    demo=None
    if panel=="split":
        demo=contact(stack,[a[0]for a in statements],mode,pre)
        pre=demo[1]
        assert all(torch.equal(q,q[::2].repeat_interleave(2,0))for q in pre)
        for j,row in enumerate(statements):
            assert row[0]==statements[j^1][0]and row[-1]==statements[j^2][-1]
        if condition=="sham":pre=(pre[0].clone(),pre[1])
        if condition=="donor":pre=(pre[0][torch.arange(len(block))^2],pre[1])
    question,after,seen,obs=contact(stack,[r[-1]for r in statements],mode,pre)
    later,end,_,_=contact(stack,[z[7]for z in block],mode,after)
    stable=fingerprint((pre,after,end,question[1],later[1]))
    roles=[z[6][0]for z in block]
    alt=[z[6][1]for z in block]
    unpack=decode(s,question[1][0])
    exact=yes(s,unpack,roles)
    wrong=yes(s,unpack,alt).all(1)
    late=yes(s,decode(s,later[1][0]),alt)[:,2]
    available=direct(floor,s,pre[0],roles)
    post=direct(floor,s,after[0],alt)
    use=question[-1][5][:,0]>0
    hold=question[-1][6][:,0]>0
    trigger=active(later)[:,0]
    extra=demo[0][-1][5][:,0]>0 if demo is not None else torch.zeros_like(use)
    opening_on=origin[:,0]
    good=(~use if panel=="quiet"else exact.all(1))&late&~(opening_on|extra|trigger)
    score=exam_only(stack,block,demo,seen,question,obs[3])if panel=="split"and condition=="both"else {}
    assert stable==fingerprint((pre,after,end,question[1],later[1]))
    result=[]
    for k,z in enumerate(block):
        scored={a:int(v[k])for a,v in score.items()}
        result.append(dict(group=z[0],goal=z[3],flip=z[2],panel=panel,arm=condition,
            deck="fresh"if z[0]>=12 else "seen",cast=pin(z[5]),request=pin(statements[k]),
            earlier=int(opening_on[k]|extra[k]),start=int(opening_on[k]),demo=int(extra[k]),
            opened=int(use[k]),kept=int(hold[k]),original_holder=int(available[k,1]),
            original_place=int(available[k,2]),switch=int(exact[k,0]),holder=int(exact[k,1]),
            place=int(exact[k,2]),correct=int(exact[k].all()),opposite=int(wrong[k]),later=int(late[k]),
            later_holder=int(post[k,1]),later_place=int(post[k,2]),unexpected=int(trigger[k]),
            whole=int(good[k]),response=pin(unpack[k].tolist()),
            remote_ppm=round(1.e6*float(obs[2][k,0])),local_ppm=round(1.e6*float(obs[4][k,0])),
            diagnostic=scored))
    return dict(stable=stable,items=result)


@torch.no_grad()
def run(h,out,i,phase):
    start=time.monotonic()
    assert phase in ("exam","repeat")and DECK==c.validate()
    check(h,start)
    reverse=phase=="repeat"
    d=folder(h,i)
    d.mkdir(parents=True,exist_ok=True)
    data=fit.source(h,out,i)
    model,rec=fit.load(h,i,"guide")
    assert data[-1]==rec["cfg"]["source"]
    stack=(*data[:3],model)
    cfg=dict(seed=i,code=code(),source=pin(data[-1]),model=rec["mark"]["file"],deck=DECK,engine=str(torch.__version__))
    dest=d/f"{phase}.json"
    if dest.exists():
        x=read(dest)
        assert pin(x["proof"])==x["stamp"]and x["proof"]["cfg"]==cfg
        return
    task=[(p,m,j)for p in c.TRIALS for m in (ARMS if p=="split"else MODES)for j in range(0,96,24)]
    r={}
    for p,m,j in order(task,reverse):
        block=c.deck()[j:j+24]
        r[p,m,j]=t=trace(stack,block,p,m)
        if m=="base":
            ref=earlier.trace(stack,block,p,"both")["data"]
            for a,b in zip(t["items"],ref,strict=True):
                for k in (set(a)&set(b))-{"arm"}:assert a[k]==b[k],(p,k)
        if j==0:check(h,start)
    for j in range(0,96,24):
        left,right=(r["split",m,j]for m in ("both","sham"))
        assert left["stable"]==right["stable"]
        for x,y in zip(left["items"],right["items"],strict=True):
            for k in x.keys()-{"arm","diagnostic"}:assert x[k]==y[k],k
    check(h,start)
    proof=dict(cfg=cfg,data=[r[k]for k in task])
    if reverse:assert proof==read(d/"exam.json")["proof"]
    stamp=pin(proof)
    save(dest,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-start))
    print("BILLFOLD",i,phase,stamp[:12],round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    fit.setup()
    h,out=map(Path,sys.argv[1:3])
    for k in sys.argv[4:]:run(h,out,int(k),sys.argv[3])
