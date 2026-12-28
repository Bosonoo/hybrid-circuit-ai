"""PLACARD. Contact replay only. Keep all private measurements sealed and independently repeatable."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sluicer_run as prev
import placard_fit as update
from placard_fit import cases as c,ARMS,DECK,guard,old,fit
from placard_cases import base
from sluicer_run import read,save,order,fingerprint,torch,pin,sha,src,ms,yes,decode,emphasize,edge,rows

ALL=("previous","sentence",*ARMS)


def code():
    return dict(parent=pin(prev.code()),learn=pin(update.code()),file=sha(Path(__file__)))


def place(h,i,m):
    p=h/update.ROOT/str(i)/m
    assert i in (1,2,3)and m in ALL and p.resolve()==p and h.is_dir()
    assert not any((u/".git").exists()for u in (p,*p.parents))
    return p


def one(stack,b,p,repeat):
    m="site"
    s=stack[2]
    a,initial,log,opening=edge(stack,[t[5]for t in b],m)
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
    d=prev.place(h,i)
    a,b=(read(d/(k+".json"))for k in ("exam","repeat"))
    z=a["proof"]
    doc,=[x for x in rows("runs","sluicer")if x["seed"]==i]
    assert z==b["proof"]and z["cfg"]["code"]==prev.code()
    assert pin(z)==doc["exam"]==a["stamp"]==b["stamp"]and sha(d/"repeat.json")==doc["repeat"]
    tasks=[(m,p,j)for m in prev.cell.MODES for p in base.PANELS for j in range(48,96,12)]
    cases={(p,j):v for (m,p,j),v in zip(tasks,z["cases"],strict=True)if m=="site"}
    return z,cases


@torch.no_grad()
def run(h,i,phase,m,frozen,prior,baseline):
    t=time.monotonic()
    guard(h,t)
    assert phase in ("exam","repeat")
    rev=phase=="repeat"
    stack,meta=frozen
    if m=="sentence":
        word,log=prev.old.learn.load(h,i,"sentence",stack[-1])
        assert fingerprint(word.state_dict())==prior["cfg"]["model"]
    elif m=="previous":
        word,log=stack[-1],None
        assert fingerprint(word.state_dict())==meta["reader"]
    else:word,log=update.load(h,i,m,stack[-1])
    net=(*stack[:-1],word)
    d=place(h,i,m)
    d.mkdir(exist_ok=True,parents=True)
    dest=d/(phase+".json")
    model=fingerprint(word.state_dict())
    cfg=dict(i=i,arm=m,reference=pin(prior),model=model,upstream=pin(meta),deck=DECK,files=code(),
             file=log["mark"]["file"]if log else meta["reader"],engine=str(torch.__version__))
    if dest.exists():
        y=read(dest)
        assert y["proof"]["cfg"]==cfg and pin(y["proof"])==y["stamp"]
        if rev:assert y["proof"]==read(d/"exam.json")["proof"]
        return
    control=src.regression(net,rev)
    no=src.challenge(net,rev)
    if m=="sentence":assert control==prior["earlier"]and no==prior["challenge"]
    tasks=[(p,j)for p in c.PANELS for j in range(48,96,12)]
    episodes={}
    for p,j in order(tasks,rev):
        sample=one(net,base.deck()[j:j+12],p,j==48 and p in ("old","changed","later_touch"))
        if m=="sentence"and p in base.PANELS:assert sample==baseline[p,j]
        episodes[p,j]=sample
        if len(episodes)%48==0:guard(h,t)
    assert fingerprint(word.state_dict())==model and fingerprint(stack[-1].state_dict())==meta["reader"]
    result=dict(cfg=cfg,earlier=control,challenge=no,cases=[episodes[k]for k in tasks])
    if rev:assert result==read(d/"exam.json")["proof"]
    stamp=pin(result)
    guard(h,t)
    save(dest,dict(proof=result,stamp=stamp,seconds=time.monotonic()-t))
    print("PLACARD",i,m,phase,stamp[:14],round(time.monotonic()-t,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    fit.setup()
    h,out=map(Path,sys.argv[1:3])
    assert c.seal()==DECK
    for argument in sys.argv[4:]:
        i=int(argument)
        fixed=old.source(h,out,i)
        prior,baseline=reference(h,i)
        for m in ALL:run(h,i,sys.argv[3],m,fixed,prior,baseline)
        del fixed,prior,baseline
