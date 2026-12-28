"""CUEFRAME. Recreate the last practice message and test unseen combinations on one frozen opening."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import helmsman_run as prior
import cueframe_cases as decks
from helmsman_run import train,pin,sha,save,read,fingerprint,torch,rows
from cueframe_cases import CROSS,MODES,STYLES,manifest,group,cross,play,learning

ROOT="v2cueframe29"


def folder(h,i):
    assert i in (1,2,3)and h.is_dir()and h==h.resolve()
    d=h/ROOT/str(i)
    assert d.resolve()==d and not any((k/".git").exists()for k in (d,*d.parents))
    d.mkdir(exist_ok=True,parents=True)
    return d


def guard(h,t):
    assert time.monotonic()-t<1800 and shutil.disk_usage(h).free>=17*2**30
    assert sum(v.stat().st_size for v in (h/ROOT).rglob("*")if v.is_file())<2**29


def code():
    return dict(base=pin(prior.code()),cases=sha(Path(decks.__file__)),probe=sha(Path(__file__)))


def ready(h,i):
    d=prior.place(h,i)
    x,y=[read(d/(p+".json"))for p in ("exam","repeat")]
    known,=[t for t in rows("runs","helmsman")if t["seed"]==i]
    u=x["proof"]
    assert u==y["proof"]and pin(u)==x["stamp"]==y["stamp"]==known["exam"]
    assert u["cfg"]["code"]==prior.code()and sha(d/"repeat.json")==known["repeat"]
    return u


def models(h,i,source):
    arms={"direct":train.base.load(h,i,"direct")[0]}
    for a in decks.s.ARMS:arms[a]=train.load(h,i,a)[0]
    assert all(fingerprint(net.state_dict())==source["cfg"]["model"][a]for a,net in arms.items())
    return arms


def frozen(floor,memory,lines,nets,rev):
    seen=floor.surface.lines(lines)
    obs=train.base.cell.observe(floor.layer,seen,memory)
    result={}
    for a in prior.old.order(MODES,rev):
        v=nets[a](obs)[0]
        assert v.isfinite().all()
        score,win=v.topk(2,1)
        result[a]=torch.cat([v.argmax(1)[:,None],
             ((score[:,0]-score[:,1])*1.e6).round().long()[:,None],
             ((v[:,0]-v[:,1])*1.e6).round().long()[:,None]],1).tolist()
    return result


def practice(i,t,floor,nets,rev,material):
    base=learning(i)[0]
    assert len(base)==128
    data={};stamps={}
    for k in prior.old.order(list(range(128)),rev):
        waves,_=group(i,k)
        memory=floor.deposit([x[0]for x in base[k]])[-1].repeat_interleave(4,0)
        stamps[k]=fingerprint(memory)
        values={}
        for w in prior.old.order([0,1],rev):
            # Same width and padding as Balanced in that episode. Padding does not enter the command.
            lines=[u[0]for u in waves[w]]
            sample=frozen(floor,memory,lines,nets,rev)
            for j in range(8):
                lead=(w+k+j)%2
                for stop in (0,1):
                    at=4*j+2+stop
                    assert waves[w][at][1]==stop
                    values[j,lead,stop]=[sample[a][at]for a in MODES]
        for j in range(8):
            data[8*k+j]=[values[j,e,q]for e in (0,1)for q in (0,1)]
        assert stamps[k]==fingerprint(memory)
        if k%16==0:guard(material,t)
    return [data[k]for k in range(1024)],pin([stamps[k]for k in range(128)])


def transfer(floor,nets,rev,source):
    seen=floor.surface.lines([x["start"]for x in play("direct")])
    state,_=floor.contact(floor.empty(24),seen)
    anchor=fingerprint(state)
    ref={(v["family"],v["early"],v["halt"]):v for v in source["conflict"]}
    assert {anchor}=={v["original"]for v in ref.values()}
    result={}
    for p in prior.old.order(CROSS[1:],rev):
        cells={}
        for family in prior.old.order(STYLES,rev):
            blocks=cross(family,p)
            for e in prior.old.order([0,1],rev):
                for q in prior.old.order([0,1],rev):
                    lines=[z[e][q]for z in blocks]
                    samples=frozen(floor,state[0],lines,nets,rev)
                    if p=="held":
                        r=ref[family,e,q]
                        assert pin(lines)==r["inputs"]
                        for a in MODES:
                            assert [v[:2]for v in samples[a]]==[[v["choice"],v["gap"]]for v in r["observed"][a]]
                    for j in range(24):
                        cells[family,j,e,q]=[samples[a][j]for a in MODES]
        result[p]=[[cells[f,j,e,q]for e in (0,1)for q in (0,1)]for f in STYLES for j in range(24)]
    assert anchor==fingerprint(state)
    return result,anchor


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")
    t=time.monotonic()
    d=folder(h,i)
    guard(h,t)
    source=ready(h,i)
    floor=train.Floor(h,out,i)
    nets=models(h,i,source)
    assert source["cfg"]["base"]==floor.mark
    census=manifest(i)
    cfg=dict(seed=i,code=code(),deck=pin(census),parent=pin(source),models=pin(source["cfg"]["model"]),
          engine=str(torch.__version__))
    rev=phase=="repeat"
    path=d/(phase+".json")
    if path.exists():
        r=read(path)
        assert r["proof"]["cfg"]==cfg and pin(r["proof"])==r["stamp"]
        if rev:assert r["proof"]==read(d/"exam.json")["proof"]
        return
    if rev:outputs,anchor=transfer(floor,nets,True,source)
    result,begin=practice(i,t,floor,nets,rev,h)
    if not rev:outputs,anchor=transfer(floor,nets,False,source)
    outputs["practice"]=result
    assert all(fingerprint(net.state_dict())==source["cfg"]["model"][a]for a,net in nets.items())
    assert floor.mark["weights"]==floor.digest()
    value=dict(cfg=cfg,start=begin,anchor=anchor,data=outputs)
    assert set(value["data"])==set(CROSS)
    if rev:assert read(d/"exam.json")["proof"]==value
    guard(h,t)
    save(path,dict(proof=value,stamp=pin(value),seconds=time.monotonic()-t))
    print("CUEFRAME",i,phase,pin(value),round(time.monotonic()-t,1))


if __name__=="__main__":
    train.setup()
    for n in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(n),sys.argv[3])
