"""CROSSCHECK. Evaluate the embedded four-way choice at the pre-expression contact only."""
from pathlib import Path
import sys,shutil,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import intermission_run as reference
import crosscheck_cases as cases
import streetcar_cell as desk
from intermission_run import (lab,identity,sim,deck,grouped,setup,save,read,sha,torch,pin)
from pilothouse_run import fingerprint

ROOT="v2crosscheckfull29"
STAMP="4f9be520dd513c5b90af6fcb59fb3d7c2f3ec433691e3ddd7cb556a2cca47b58"


def place(h,i):
    assert h==h.resolve()and h.is_dir() and i in (1,2,3)
    d=h/ROOT/str(i)
    assert d.resolve()==d and not any((p/".git").exists()for p in (d,*d.parents))
    d.mkdir(exist_ok=True,parents=True)
    return d


def guard(d,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(d).free>17*2**30+12*2**20
    assert sum(p.stat().st_size for p in d.iterdir()if p.is_file())<52*2**20


def settings(h,i):
    assert cases.proof(i)==STAMP
    baseline=reference.config(h,i,reference.reference(h,i))
    home=reference.folder(h,i)
    assert read(home/"ready.json")["cfg"]==baseline
    return dict(seed=i,pack=baseline["package"],prior=pin(baseline),deck=STAMP,
                code=sha(Path(__file__)),cases=sha(Path(cases.__file__)),
                previous=sha(Path(reference.__file__)),engine=str(torch.__version__)),baseline


def native(h,i,base,n):
    d=reference.folder(h,i)
    x,y=[reference.sealed(d,base,{},"coupled",n,p) for p in ("exam","repeat")]
    assert x["proof"]==y["proof"]
    return x["digest"],x["proof"]["data"]["history"]


def signal(author,text,state):
    # No target cue, turn type, correctness, history number or restore stamp.
    net=author.net
    features=author.surface.lines([text])
    bank,prior=state
    new,_,_,kept,_,_,_,_=author.signals(net,net.threader,bank,features,prior)
    a,rank,site,tape,quality,hops,cost,raw,silence,strength=author.sample
    top,index=net.floor.spell(raw[:,64:].reshape(6,32)).topk(2,1)
    info=dict(query=pin(text),order=a.argmax(1).item(),prob=a.exp()[0].tolist(),
              rank=rank.argmax().item(),site=site.argmax().item(),depth=hops.item(),
              logical=cost.item(),actual=tape.size(1),quality=quality[0].tolist(),
              margin=(top[:,0]-top[:,1]).tolist(),internal=index[:,0].tolist(),
              quiet=silence.item(),route=strength.item(),bank=fingerprint(new))
    assert new.isfinite().all() and kept.isfinite().all()
    return info,(new,kept)


def contest(author,prior,i,j,expected,reverse):
    tests=cases.branches(i,j)
    before=fingerprint(prior)
    result=[None]*len(tests)
    for k in range(len(tests))[::-1 if reverse else 1]:
        line=tests[k][6]
        record,_=signal(author,line,prior)
        if line==deck(i)[4*j]["turns"][1][1]:
            assert all(expected[name]==v for name,v in record.items())
        result[k]=record
    assert fingerprint(prior)==before
    for k,x in enumerate(result):
        for y in result[:k]:
            if y["query"]==x["query"]:assert x==y
    return dict(before=before,values=result)


def trial(author,h,i,base,n,reverse):
    stamp,answers=native(h,i,base,n)
    bank=author.net.floor.initial(1)
    state=bank,desk.cell.empty(bank)
    extra=None
    seen=[]
    for k,((role,text),reply)in enumerate(zip(deck(i)[n]["turns"],answers,strict=True)):
        if cases.fork(i,n) and k==1:
            assert role=="story"
            extra=contest(author,state,i,n//4,reply,reverse)
        got,state=signal(author,text,state)
        for key,v in got.items():
            assert v==reply[key],(n,k,key)
        seen.append(got)
    return dict(n=n,prior=stamp,history=seen,extra=extra)


@torch.no_grad()
def run(h,i,phase):
    t=time.monotonic()
    d=place(h,i)
    guard(d,t)
    assert phase in ("check","exam","repeat")
    cfg,base=settings(h,i)
    actor,receipt=grouped(lambda:lab.load(h,i,"returning","joint"))
    assert receipt["sha"]==cfg["pack"]
    old=identity(actor)
    author=actor.author
    rev=phase=="repeat"
    result={}
    ids=[0,36,103] if phase=="check" else list(range(144))
    with sim.model.routed(author.net,"slow"):
        for j,n in enumerate(ids[::-1 if rev else 1]):
            result[n]=trial(author,h,i,base,n,rev)
            if j%24==0:
                guard(d,t)
                print("CROSSCHECK",i,phase,j,round(time.monotonic()-t,1),flush=True)
    assert old==identity(actor)
    ze=dict(cfg=cfg,items=[result[n]for n in ids])
    for other in ("check","exam","repeat"):
        dest=d/(other+".json")
        assert dest==dest.resolve()
        if other!=phase and other!="check" and not rev:continue
        if not dest.exists():
            assert other==phase
            continue
        stored=lab.sealed(dest)["proof"]
        assert stored["cfg"]==cfg
        assert all(item==result[item["n"]]for item in stored["items"])
        if other==phase or other!="check":assert ze==stored
    dest=d/(phase+".json")
    guard(d,t)
    if not dest.exists():save(dest,dict(proof=ze,digest=pin(ze),seconds=time.monotonic()-t))
    assert lab.sealed(dest)["proof"]==ze
    guard(d,t)
    print("CROSSCHECK",i,phase,len(ids),pin(ze),round(time.monotonic()-t,2),flush=True)


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
