"""SLUICE. A matched diagnostic of mixing and conditional protection."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import recastr_fit as learn
import sluice_cell as cell
import sluice_cases as c
from recast_run import fit,src,decode,yes,order,source,read,save,pin,sha,torch,fingerprint,rows

ROOT="v2sluice28"
DECK="5fea913d86aa20579aecc4dee44f3cffc97003e143b361faaa3fe7445267ab94"


def code():
    return dict(previous=pin(learn.code()),cell=sha(Path(cell.__file__)),
                cases=sha(Path(c.__file__)),file=sha(Path(__file__)))


def place(h,i):
    d=h/ROOT/str(i)
    assert i in (1,2,3)and d.resolve()==d and h.is_dir()
    assert not any((u/".git").exists()for u in (d,*d.parents))
    return d


def guard(h,t):
    assert time.monotonic()-t<1500 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<512*2**20


def start(h,out,i):
    stack,parent=source(h,out,i)
    word,fitdoc=learn.load(h,i,"sentence",stack[-1])
    previous=learn.place(h,i,"sentence")
    a,b=(read(previous/(v+".json"))for v in ("exam","repeat"))
    hdr,=[v for v in rows("runs","recastr")if v["seed"]==i and v["arm"]=="sentence"]
    z=a["proof"]
    assert z==b["proof"]and pin(z)==a["stamp"]==b["stamp"]==hdr["exam"]
    assert hdr["repeat"]==sha(previous/"repeat.json")
    assert fingerprint(word.state_dict())==hdr["model"]==z["cfg"]["model"]
    assert z["cfg"]["file"]==fitdoc["mark"]["file"]and z["cfg"]["source"]==parent
    return (*stack[:-1],word),z


def edge(stack,lines,mode,prior=None):
    floor,layer,s,reader=stack
    if prior is None:
        bank=floor.initial(len(lines))
        subject=src.cell.inherited.empty(bank)
    else:bank,subject=prior
    x,obs=cell.step(floor,layer,reader,bank,s.lines(lines),subject,mode)
    assert x[0].isfinite().all()and x[0].abs().max()<=1.00001 and x[1][0].isfinite().all()
    return x,(x[0],x[3]),obs


def ms(x):return round(float(x)*1000000)


def one(stack,b,p,m,repeat):
    s=stack[2]
    a,initial,log=edge(stack,[t[5]for t in b],m)
    before=fingerprint(initial)
    lines=[c.ask(t,p)for t in b]
    assert all(len(z)==len(lines[0])for z in lines)and len(lines[0])in (1,2)
    prior=initial
    demo=torch.zeros(len(b),dtype=torch.bool)
    if len(lines[0])==2:
        show,prior,_=edge(stack,[q[0]for q in lines],m,prior)
        demo=show[-1][5][:,0]>0
    query=[u[-1]for u in lines]
    mark=fingerprint(prior)
    x,post,obs=edge(stack,query,m,prior)
    saved=fingerprint(post)
    later,end,_=edge(stack,[v[7]for v in b],m,post)
    if repeat:
        z,copy,_=edge(stack,list(query),m,tuple(v.clone()for v in prior))
        assert fingerprint(copy)==saved and fingerprint(z[1])==fingerprint(x[1])
    assert fingerprint(initial)==before and fingerprint(prior)==mark and fingerprint(post)==saved
    _,_,path,echo,direct,_=obs
    effective=cell.emphasize(direct)if m in ("joint","local")else direct
    signal=x[-1][7]
    # Evaluation only. Swap only the association bank after recording all real responses.
    roles=[v[6][0]for v in b];others=[v[6][1]for v in b]
    swap=torch.zeros_like(demo)
    if len(lines[0])==2:
        assert all(query[j]==query[j^2]and roles[j^2]==others[j]for j in range(len(b)))
        donor=(prior[0][torch.arange(len(b))^2],prior[1])
        alt,_,_=edge(stack,query,m,donor)
        swap=yes(s,decode(s,alt[1][0]),others).all(1)
        assert fingerprint(prior)==mark
    unpack=decode(s,x[1][0])
    placed=yes(s,unpack,roles)
    wrong=yes(s,unpack,others).all(1)
    raw=yes(s,decode(s,signal),roles).all(1)
    past=yes(s,decode(s,echo),roles).all(1)
    suffix=yes(s,decode(s,later[1][0]),others)[:,2]
    delta=(log[0]-initial[0]).abs().flatten(1).sum(1)
    got=placed.all(1)
    opened=x[-1][5][:,0]>0
    early=src.active(a)[:,0];late=src.active(later)[:,0]
    good=(~opened if p=="original_quiet"else got)&suffix&~demo&~early&~late
    examples=[]
    for j,t in enumerate(b):
        examples.append(dict(prompt=pin(lines[j]),answer=pin(unpack[j].tolist()),
          direct=ms(direct[j,0]),used=ms(effective[j,0]),read=ms(x[-1][5][j,0]),written=ms(delta[j]),
          opening=int(early[j]),demo=int(demo[j]),opened=int(opened[j]),late=int(late[j]),
          raw=int(raw[j]),past=int(past[j]),tool=int(placed[j,0]),actor=int(placed[j,1]),
          site=int(placed[j,2]),internal=int(got[j]),other=int(wrong[j]),later=int(suffix[j]),
          whole=int(good[j]),swap=int(swap[j])))
    return dict(before=before,anchor=mark,after=saved,signals=fingerprint(x[1]),
                final=fingerprint(end),examples=examples)


def parity(episodes,meta):
    for g in range(4):
        for p in c.CORE:
            current=episodes["normal",p,g*12+48]
            original=meta["cases"][4*c.base.ARMS.index(p)+g]
            assert (current["before"],current["after"],current["signals"],current["final"])==(
                original["before"],original["post"],original["signals"],original["end"])
            for v,r in zip(current["examples"],original["records"],strict=True):
                assert v["answer"]==r["response"]and v["internal"]==r["internal"]and v["later"]==r["later"]


@torch.no_grad()
def run(h,out,i,phase):
    t=time.monotonic()
    guard(h,t)
    d=place(h,i)
    d.mkdir(exist_ok=True,parents=True)
    assert phase in ("exam","repeat")and c.verify()==DECK
    rev=phase=="repeat"
    dest=d/(phase+".json")
    stack,meta=start(h,out,i)
    cfg=dict(i=i,prior=pin(meta),model=meta["cfg"]["model"],code=code(),engine=str(torch.__version__),deck=DECK)
    if dest.exists():
        raw=read(dest)
        assert pin(raw["proof"])==raw["stamp"]and raw["proof"]["cfg"]==cfg
        return
    old=src.regression(stack,rev)
    controls=src.challenge(stack,rev)
    assert old==meta["earlier"]and controls==meta["challenge"]
    schedule=[(m,p,j)for m in cell.MODES for p in c.PANELS for j in range(48,96,12)]
    episodes={}
    for m,p,j in order(schedule,rev):
        episodes[m,p,j]=one(stack,c.deck()[j:j+12],p,m,j==48 and p in ("old","changed","later_show"))
        if len(episodes)%100==0:
            guard(h,t)
            print("SLUICE",i,phase,len(episodes),round(time.monotonic()-t,1),flush=True)
    parity(episodes,meta)
    assert fingerprint(stack[-1].state_dict())==cfg["model"]
    proof=dict(cfg=cfg,earlier=old,challenge=controls,cases=[episodes[k]for k in schedule])
    if rev:assert proof==read(d/"exam.json")["proof"]
    stamp=pin(proof)
    guard(h,t)
    save(dest,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-t))
    print("SLUICE",i,phase,stamp[:16],flush=True)


if __name__=="__main__":
    fit.setup()
    for arg in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(arg),sys.argv[3])
