"""PLACARDR. Paired instantaneous read diagnostics with no new fitting or simulated devices."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import placard_run as pa
import placardr_cases as c
import placardr_cell as cell
from placard_run import read,save,order,fingerprint,torch,pin,sha,src,ms,yes,decode,rows
from placardr_cases import MODES,PANELS,base

DECK="155f1eca01982bc06e4f757798b4a9da747cb556c2f6f76dac99be27fa031eb0"
ROOT="v2placardr28"
ARM="full_range"


def place(h,i):
    p=h/ROOT/str(i)
    assert i in (1,2,3)and p.resolve()==p and h.is_dir()
    assert not any((u/".git").exists()for u in (p,*p.parents))
    return p


def guard(h,t):
    assert time.monotonic()-t<1500 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<512*2**20


def edge(stack,lines,prior=None):
    floor,layer,s,reader=stack
    if prior is None:
        bank=floor.initial(len(lines))
        subject=src.cell.inherited.empty(bank)
    else:bank,subject=prior
    x,obs,answers=cell.compare(floor,layer,reader,bank,s.lines(lines),subject)
    assert x[0].isfinite().all()and x[0].abs().max()<=1.00001
    return x,(x[0],x[3]),obs,answers


def one(stack,b,p,repeat,known):
    s=stack[2]
    a,initial,_,op=edge(stack,[t[5]for t in b])
    before=fingerprint(initial)
    lines=[c.ask(t,p)for t in b]
    assert all(len(z)==len(lines[0])for z in lines)and len(lines[0])in (1,2)
    prior=initial
    demo=torch.zeros(len(b),dtype=torch.bool)
    lead=dict(account=fingerprint(op))
    if len(lines[0])==2:
        show,prior,_,transfer=edge(stack,[q[0]for q in lines],prior)
        demo=show[-1][5][:,0]>0
        lead.update(demo=fingerprint(transfer))
    query=[u[-1]for u in lines]
    mark=fingerprint(prior)
    x,post,obs,answers=edge(stack,query,prior)
    saved=fingerprint(post)
    later,end,_,again=edge(stack,[v[7]for v in b],post)
    if repeat:
        z,copy,_,controlled=edge(stack,list(query),tuple(v.clone()for v in prior))
        assert fingerprint(copy)==saved and fingerprint(controlled)==fingerprint(answers)
    assert fingerprint(initial)==before and fingerprint(prior)==mark and fingerprint(post)==saved
    _,_,path,echo,direct,_=obs
    roles=[v[6][0]for v in b];others=[v[6][1]for v in b]
    foreign={}
    if len(lines[0])==2:
        assert all(query[j]==query[j^2]and roles[j^2]==others[j]for j in range(len(b)))
        donor=(prior[0][torch.arange(len(b))^2],prior[1])
        _,_,_,foreign=edge(stack,query,donor)
        assert fingerprint(prior)==mark
    early=src.active(a)[:,0];late=src.active(later)[:,0]
    opened=x[-1][5][:,0]>0
    checks=dict(before=before,anchor=mark,after=saved,final=fingerprint(end))
    if known:
        assert all(known[k]==v for k,v in checks.items())and fingerprint(x[1])==known["signals"]
    results={}
    for m in MODES:
        unpack=decode(s,answers[m])
        placed=yes(s,unpack,roles)
        wrong=yes(s,unpack,others).all(1)
        swap=yes(s,decode(s,foreign[m]),others).all(1)if foreign else torch.zeros_like(demo)
        suffix=yes(s,decode(s,again[m]),others)[:,2]
        got=placed.all(1)
        good=(~opened if p=="original_quiet"else got)&suffix&~demo&~early&~late
        f=cell.amount(direct,m)
        data=[]
        for j in range(len(b)):
            row=dict(prompt=pin(lines[j]),answer=pin(unpack[j].tolist()),
                direct=ms(direct[j,0]),used=ms(f[j,0]),read=ms(x[-1][5][j,0]),
                opening=int(early[j]),demo=int(demo[j]),opened=int(opened[j]),late=int(late[j]),
                tool=int(placed[j,0]),actor=int(placed[j,1]),site=int(placed[j,2]),
                internal=int(got[j]),other=int(wrong[j]),later=int(suffix[j]),
                whole=int(good[j]),swap=int(swap[j]))
            if known and m=="boost":
                ref=known["examples"][j]
                assert all(ref[k]==v for k,v in row.items())
            data.append(row)
        results[m]=data
    return dict(**checks,lead=lead,signals=fingerprint(answers),follow=fingerprint(again),
                exchange=fingerprint(foreign)if foreign else "none",arms=results)


def reference(h,i):
    d=pa.place(h,i,ARM)
    a,b=(read(d/(k+".json"))for k in ("exam","repeat"))
    z=a["proof"]
    doc,=[x for x in rows("runs","placard")if x["seed"]==i and x["arm"]==ARM]
    assert z==b["proof"]and z["cfg"]["files"]==pa.code()and z["cfg"]["deck"]==pa.DECK
    assert pin(z)==doc["exam"]==a["stamp"]==b["stamp"]and sha(d/"repeat.json")==doc["repeat"]
    tasks=[(p,j)for p in pa.c.PANELS for j in range(48,96,12)]
    return z,dict(zip(tasks,z["cases"],strict=True))


@torch.no_grad()
def run(h,out,i,phase):
    t=time.monotonic()
    d=place(h,i)
    d.mkdir(exist_ok=True,parents=True)
    guard(h,t)
    assert phase in ("exam","repeat")
    rev=phase=="repeat"
    ref,known=reference(h,i)
    stack,meta=pa.old.source(h,out,i)
    word,log=pa.update.load(h,i,ARM,stack[-1])
    net=(*stack[:-1],word)
    model=fingerprint(word.state_dict())
    assert model==ref["cfg"]["model"]and pin(meta)==ref["cfg"]["upstream"]
    assert log["mark"]["file"]==ref["cfg"]["file"]
    cfg=dict(i=i,model=model,reference=pin(ref),parent=log["mark"]["file"],deck=DECK,
             files=[sha(Path(k))for k in (__file__,cell.__file__,c.__file__)],engine=str(torch.__version__))
    dest=d/(phase+".json")
    if dest.exists():
        y=read(dest)
        assert y["proof"]["cfg"]==cfg and pin(y["proof"])==y["stamp"]
        if rev:assert y["proof"]==read(d/"exam.json")["proof"]
        return
    tasks=[(p,j)for p in PANELS for j in range(48,96,12)]
    episodes={}
    for p,j in order(tasks,rev):
        episodes[p,j]=one(net,base.deck()[j:j+12],p,j==48,known.get((p,j)))
        if len(episodes)%48==0:guard(h,t)
    assert fingerprint(word.state_dict())==model and fingerprint(stack[-1].state_dict())==meta["reader"]
    result=dict(cfg=cfg,cases=[episodes[k]for k in tasks])
    if rev:assert result==read(d/"exam.json")["proof"]
    stamp=pin(result)
    guard(h,t)
    save(dest,dict(proof=result,stamp=stamp,seconds=time.monotonic()-t))
    print("PLACARDR",i,phase,stamp[:14],round(time.monotonic()-t,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    pa.fit.setup()
    h,out=map(Path,sys.argv[1:3])
    assert c.verify()==DECK
    for x in sys.argv[4:]:run(h,out,int(x),sys.argv[3])
