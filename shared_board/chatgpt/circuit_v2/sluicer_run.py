"""SLUICER. Separate earlier contamination from loss of later links."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sluice_run as old
from sluice_run import fit,c,src,decode,yes,order,source,read,save,pin,sha,torch,fingerprint,rows,ms,start,DECK
from sluice_cell import emphasize
import sluicer_cell as cell
ROOT="v2sluicer28"


def code():
    return dict(previous=pin(old.code()),run=sha(Path(__file__)),cell=sha(Path(cell.__file__)))


def place(h,i):
    d=h/ROOT/str(i)
    assert i in (1,2,3)and d.resolve()==d and h.is_dir()
    assert not any((u/".git").exists()for u in (d,*d.parents))
    return d


def guard(h,t):
    assert time.monotonic()-t<1500 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<512*2**20


def edge(stack,lines,mode,prior=None):
    floor,layer,s,reader=stack
    if prior is None:
        bank=floor.initial(len(lines))
        subject=src.cell.inherited.empty(bank)
    else:bank,subject=prior
    x,obs,record=cell.step(floor,layer,reader,bank,s.lines(lines),subject,mode)
    assert x[0].isfinite().all()and x[0].abs().max()<=1.00001 and x[1][0].isfinite().all()
    return x,(x[0],x[3]),obs,record


def one(stack,b,p,m,repeat):
    s=stack[2]
    a,initial,log,opening=edge(stack,[t[5]for t in b],cell.examiner(m,True))
    m=cell.examiner(m,False)
    before=fingerprint(initial)
    lines=[c.ask(t,p)for t in b]
    assert all(len(z)==len(lines[0])for z in lines)and len(lines[0])in (1,2)
    prior=initial
    demo=torch.zeros(len(b),dtype=torch.bool)
    transfer=None
    if len(lines[0])==2:
        show,prior,_,transfer=edge(stack,[q[0]for q in lines],m,prior)
        demo=show[-1][5][:,0]>0
    query=[u[-1]for u in lines]
    mark=fingerprint(prior)
    x,post,obs,current=edge(stack,query,m,prior)
    saved=fingerprint(post)
    later,end,_,_=edge(stack,[v[7]for v in b],m,post)
    if repeat:
        z,copy,_,_=edge(stack,list(query),m,tuple(v.clone()for v in prior))
        assert fingerprint(copy)==saved and fingerprint(z[1])==fingerprint(x[1])
    assert fingerprint(initial)==before and fingerprint(prior)==mark and fingerprint(post)==saved
    _,_,path,echo,direct,_=obs
    effective=emphasize(direct)
    signal=x[-1][7]
    # Evaluation only. Swap only the association bank after recording all real responses.
    roles=[v[6][0]for v in b];others=[v[6][1]for v in b]
    swap=torch.zeros_like(demo)
    if len(lines[0])==2:
        assert all(query[j]==query[j^2]and roles[j^2]==others[j]for j in range(len(b)))
        donor=(prior[0][torch.arange(len(b))^2],prior[1])
        alt,_,_,_=edge(stack,query,m,donor)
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
    if transfer is None:transfer=current
    examples=[]
    for j,t in enumerate(b):
        examples.append(dict(**{a+"_"+k:ms(w[j])for a,r in (("account",opening),("transfer",transfer))for k,w in r.items()},
          prompt=pin(lines[j]),answer=pin(unpack[j].tolist()),
          direct=ms(direct[j,0]),used=ms(effective[j,0]),read=ms(x[-1][5][j,0]),written=ms(delta[j]),
          opening=int(early[j]),demo=int(demo[j]),opened=int(opened[j]),late=int(late[j]),
          raw=int(raw[j]),past=int(past[j]),tool=int(placed[j,0]),actor=int(placed[j,1]),
          site=int(placed[j,2]),internal=int(got[j]),other=int(wrong[j]),later=int(suffix[j]),
          whole=int(good[j]),swap=int(swap[j])))
    return dict(before=before,anchor=mark,after=saved,signals=fingerprint(x[1]),
                final=fingerprint(end),examples=examples)


def reference(h,i):
    d=old.place(h,i)
    a,b=(read(d/(k+".json"))for k in ("exam","repeat"))
    z=a["proof"]
    doc,=[x for x in rows("runs","sluice")if x["seed"]==i]
    assert z==b["proof"]and z["cfg"]["code"]==old.code()
    assert pin(z)==doc["exam"]==a["stamp"]==b["stamp"]and sha(d/"repeat.json")==doc["repeat"]
    return z


def parity(episodes,meta):
    ref={(m,p,j):v for (m,p,j),v in zip(((m,p,j)for m in old.cell.MODES
        for p in c.PANELS for j in range(48,96,12)),meta["cases"],strict=True)}
    for (m,p,j),u in episodes.items():
        if m not in ("local","joint"):continue
        z=ref[m,p,j]
        for k,v in z.items():
            if k!="examples":assert v==u[k]
            else:
                for a,b in zip(v,u[k],strict=True):
                    assert a=={k:b[k]for k in a}


@torch.no_grad()
def run(h,out,i,phase):
    t=time.monotonic()
    guard(h,t)
    d=place(h,i)
    d.mkdir(exist_ok=True,parents=True)
    assert phase in ("exam","repeat")and c.verify()==DECK
    rev=phase=="repeat"
    dest=d/(phase+".json")
    stack,parent=start(h,out,i)
    meta=reference(h,i)
    assert meta["cfg"]["prior"]==pin(parent)
    cfg=dict(i=i,prior=pin(meta),model=meta["cfg"]["model"],code=code(),engine=str(torch.__version__),deck=DECK)
    if dest.exists():
        raw=read(dest)
        assert pin(raw["proof"])==raw["stamp"]and raw["proof"]["cfg"]==cfg
        return
    early=src.regression(stack,rev)
    controls=src.challenge(stack,rev)
    assert early==meta["earlier"]and controls==meta["challenge"]
    schedule=[(m,p,j)for m in cell.MODES for p in c.PANELS for j in range(48,96,12)]
    episodes={}
    for m,p,j in order(schedule,rev):
        episodes[m,p,j]=one(stack,c.deck()[j:j+12],p,m,j==48 and p in ("old","changed","later_show"))
        if len(episodes)%100==0:
            guard(h,t)
            print("SLUICER",i,phase,len(episodes),round(time.monotonic()-t,1),flush=True)
    parity(episodes,meta)
    assert fingerprint(stack[-1].state_dict())==cfg["model"]
    proof=dict(cfg=cfg,earlier=early,challenge=controls,cases=[episodes[k]for k in schedule])
    if rev:assert proof==read(d/"exam.json")["proof"]
    stamp=pin(proof)
    guard(h,t)
    save(dest,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-t))
    print("SLUICER",i,phase,stamp[:16],flush=True)


if __name__=="__main__":
    fit.setup()
    for arg in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(arg),sys.argv[3])
