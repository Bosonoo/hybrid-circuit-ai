"""BOOKCLOTH. Measure the actual pre-answer numerical contacts independent of prose generation."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookcloth_cases as w
import bookcloth_counts as score
import bookcloth_cell as cell
import threader2_fit as tr
from threader2_fit import torch,studio,read,save,sha,pin,fingerprint,guard
from report import output
from loom_counts import rows


def files():
    return {**tr.code(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
        ("bookcloth_cases","bookcloth_cell","bookcloth_probe","bookcloth_counts","threader_cell","latchkey_cell")}}


def path(home,i):
    d=home/"v2bookcloth27"/str(i)
    assert i in (1,2,3)and d==d.resolve()and not any((v/".git").exists()for v in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def decode(book,signal):
    z=(signal@book.T).topk(2,dim=-1)
    safe=z.values[:,:,0]-z.values[:,:,1]>1.e-6
    return torch.where(safe,z.indices[:,:,0],-1).view(-1,3,cell.WIDTH).tolist()


def individual(s,actor,model,i,a,batch,start,back):
    surface=actor.surface
    floor=actor.net.floor
    n=len(batch)
    memory=floor.initial(n)
    subject=cell.empty(memory)
    def seen(lines):return surface.lines(list(lines))
    # Subject updates and deposits depend on owner contacts alone. No target
    # tokens, author outputs or later words are fed to these paths.
    for step in range(4):
        features=seen(x[0][step]for x in batch)
        memory,_,_,subject,*_=cell.contact(floor,model,memory,features,subject,"both",True)
    signature=fingerprint((memory,subject))
    names=[fingerprint(t)for t in subject]
    bank=actor.surface.book
    other=torch.arange(n)^1
    def order(values):return tuple(reversed(values))if back else tuple(values)
    trial={}
    for j in order(range(5)):
        requests=[x[1][j]for x in batch]
        view=seen(requests)
        for mode in order(w.PROBES):
            old=subject[other] if mode=="donor"else subject.clone()if mode=="sham"else subject
            variant=mode if mode in w.MODES else "both"
            m,(sg,_),_,nxt,_,_,gain=cell.contact(floor,model,memory,view,old,variant,True)
            symbols=decode(bank,sg)
            result=[]
            for k,(_,_,roles,_)in enumerate(batch):
                target=roles[int(j==2)]
                other_role=roles[1-int(j==2)]
                def full(row):
                    good=[]
                    for v,piece in zip(row,symbols[k],strict=True):
                        expect=[*surface.ids(v),3]
                        good.append(int(piece[:len(expect)]==expect))
                    return good
                q=full(target)
                result.append(dict(seed=i,arm=a,branch=w.BRANCH[j],mode=mode,j=start+k,
                     item=q[0],owner=q[1],place=q[2],all3=int(all(q)),
                     rival=int(all(full(other_role))),over=int(any(len(surface.ids(v))>=cell.WIDTH for v in target)),
                     borrow=int(q[1]and q[2]),strong=int(gain[k,0]>=.85),faint=int(gain[k,0]<.15),
                     ppm=round(1.e6*gain[k,0].item()),line=pin(requests[k]),
                     original=signature,deposit=fingerprint(m[k]),signal=fingerprint(sg[k]),
                     hold=fingerprint(nxt[k]),from_subject=names[k^int(mode=="donor")]))
            trial[f"{j}_{mode}"]=result
    assert signature==fingerprint((memory,subject))
    s[str(start)]=trial


@torch.no_grad()
def measure(home,i,back):
    start=time.monotonic()
    guard(home,start)
    cases=w.deck()
    assert pin(cases)==score.PIN
    w.check(cases)
    actor=studio.load_model(home,i,"mixed")
    actor.surface.mem={}
    writer=fingerprint(actor.net.state_dict())
    assert writer==studio.evidence(i,"mixed")["model"]and actor.arm=="focus"
    response={}
    models={}
    for a in (w.ARMS[::-1]if back else w.ARMS):
        gate,cfg=tr.load(home,i,a)
        record,=[r for r in rows("fits","threader2")if r["seed"]==i and r["arm"]==a]
        assert fingerprint(gate.state_dict())==record["model"]and cfg["mark"]["file"]==record["final"]
        models[a]=record["model"]
        result={}
        for j in (range(36,-1,-12)if back else range(0,48,12)):
            individual(result,actor,gate,i,a,cases[j:j+12],j,back)
        response[a]=result
        assert fingerprint(gate.state_dict())==record["model"]
        guard(home,start)
    assert writer==fingerprint(actor.net.state_dict())
    p=dict(seed=i,writer=writer,models=models,results=response,course=score.PIN,
           script=files(),engine=str(torch.__version__))
    folder=path(home,i)
    dest=folder/("repeat.json"if back else "exam.json")
    if back:assert p==read(folder/"exam.json")["proof"]
    if dest.exists():assert p==read(dest)["proof"]
    else:save(dest,dict(proof=p,hash=pin(p),seconds=time.monotonic()-start))
    print("BOOKCLOTH",i,dest.stem,pin(p)[:16],round(time.monotonic()-start,2),flush=True)


def report(home):
    runs=[]
    sites=[]
    for i in (1,2,3):
        d=path(home,i)
        x,y=[read(d/(s+".json"))for s in ("exam","repeat")]
        p=x["proof"]
        assert p==y["proof"]and p["seed"]==i and p["script"]==files()and p["course"]==score.PIN
        assert x["hash"]==y["hash"]==pin(p)
        for a in w.ARMS:
            block=p["results"][a]
            data=[z for j in range(0,48,12)for k in range(5)for q in w.PROBES for z in block[str(j)][f"{k}_{q}"]]
            sites+=data
            runs.append(dict(seed=i,arm=a,author=p["writer"],gate=p["models"][a],
                source=pin(p["script"]),course=p["course"],exam=x["hash"],replay=sha(d/"repeat.json"),
                units=pin(data),first_ms=round(x["seconds"]*1.e3),reverse_ms=round(y["seconds"]*1.e3)))
    for k,v in dict(fits=runs,sites=sites,**score.collect(runs,sites)).items():
        for j in range(0,len(v),360):output(f"bookcloth_{k}_{j//360+1:03d}.csv",v[j:j+360])
    score.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home=Path(sys.argv[1])
    if sys.argv[2]=="grade":report(home)
    else:
        assert sys.argv[2]in ("exam","repeat")
        for i in (1,2,3):measure(home,i,sys.argv[2]=="repeat")
