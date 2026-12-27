"""FOOTLIGHTS. Restore both frozen BATONR readers for all starts and courses."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import footlights_cases as cases
import batonr_measure as lab
from batonr_measure import fit,torch,read,save,pin,fingerprint,sha,ARMS
from loom_counts import rows,buckets
DECK="bb4e40ae403f168804f7ecdd9a8f20b67e7401c16651bc3fb1fa28c8e5f36282"


def code():
    return dict(lab.scripts(),footlights_probe=sha(Path(__file__)),
                footlights_cases=sha(Path(cases.__file__)))


def location(home,i):
    assert i in (1,2,3)
    d=home/"v2footlights28"/str(i)
    assert d.resolve()==d and not any((p/".git").exists()for p in (d,*d.parents))
    return d


def guard(home,start):
    fit.guard(home,start)
    assert time.monotonic()-start<3600
    assert sum(f.stat().st_size for f in (home/"v2footlights28").rglob("*")if f.is_file())<512*2**20


@torch.no_grad()
def run(home,i,phase):
    start=time.monotonic()
    guard(home,start)
    assert phase in ("exam","repeat")
    reverse=phase=="repeat"
    def order(x):return list(x)[::-1]if reverse else list(x)
    r=buckets(rows("fits","batonr"),"seed","arm")
    s=fit.prev.get_surface(home,i)
    data=cases.deck()
    assert pin(data)==DECK
    d=location(home,i)
    d.mkdir(exist_ok=True,parents=True)
    source=fingerprint(s.body)
    block={}
    for a in order(ARMS):
        m,record=fit.load(home,i,a)
        val,=r[i,a]
        assert val["surface"]==source and val["writer"]==record["cfg"]["writer"]
        assert val["model"]==fingerprint(m.state_dict()) and record["mark"]["file"]==val["checkpoint"]
        assert sha(fit.path(home,i,a)/"fit.json")==val["receipt"]
        block[a]=m
    logs={}
    for offset in order(range(0,len(data),24)):
        ks=order(range(offset,offset+24))
        strings=[data[j]["line"]for j in ks]
        seen=s.lines(strings)
        contact=torch.tensor(cases.contact(strings,seen[0].size(1))).float()
        # No contacts or expected spans are handed to the frozen models.
        normal={a:m.read(seen)[0]for a,m in block.items()}
        for t,j in enumerate(ks):
            length=len(cases.word.findall(strings[t]))
            x,z,valid=[v[t,:length].contiguous()for v in seen]
            assert x.shape==(length,39)and valid.all()
            results={a:u[t,:length+1].tolist()for a,u in normal.items()}
            logs[j]=dict(case=pin(data[j]),original=fingerprint(x),spell=fingerprint(z),
                extra=fingerprint(contact[t,:length].contiguous()),n=length,
                pieces=pin(list(s.ids(strings[t]))),predictions=results)
        guard(home,start)
    for a,m in block.items():assert r[i,a][0]["model"]==fingerprint(m.state_dict())
    ref=dict(seed=i,surface=source,scripts=code(),deck=DECK,models={a:r[i,a][0]["model"]for a in ARMS})
    proof=dict(**ref,logs=[logs[j]for j in range(len(data))])
    stamp=pin(proof)
    f=d/(phase+".json")
    if f.exists():assert read(f)["proof"]==proof
    else:save(f,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-start))
    print(i,phase,stamp[:16],round(time.monotonic()-start,2),flush=True)


def grade(home):
    from report import output
    import footlights_counts as counts
    runs=[]
    signals=[]
    items=[]
    data=cases.deck()
    assert pin(data)==DECK
    for i in (1,2,3):
        d=location(home,i)
        x,y=[read(d/(p+".json"))for p in ("exam","repeat")]
        for v in (x,y):
            assert v["stamp"]==pin(v["proof"])and v["proof"]["scripts"]==code()
            assert v["proof"]["deck"]==DECK and v["proof"]["seed"]==i
        first,second=(r["proof"]["logs"]for r in (x,y))
        for j,(u,v)in enumerate(zip(first,second,strict=True)):
            attrs={k:w for k,w in u.items()if k!="predictions"}
            assert all(v[k]==w for k,w in attrs.items())and u["case"]==pin(data[j])
            signals.append(dict(seed=i,idx=j,**attrs))
        for a in ARMS:
            assert x["proof"]["models"][a]==y["proof"]["models"][a]
            high=0
            values=[]
            for j,(left,right)in enumerate(zip(first,second,strict=True)):
                u,v=[o["predictions"][a]for o in (left,right)]
                assert len(u)==first[j]["n"]+1 and abs(sum(u)-1)<1.e-5
                high=max(high,max(abs(z-k)for z,k in zip(u,v,strict=True)))
                m,n=(lab.mark(data[j],w)for w in (u,v))
                assert all(m[k]==n[k]for k in ("desired","hit","top","majority"))
                distance=max(abs(z-k)for z,k in zip(u,first[j^1]["predictions"][a],strict=True))
                values.append(dict(seed=i,arm=a,idx=j,**m,delta=round(1.e10*distance)))
            assert high<2.e-5
            items.extend(values)
            runs.append(dict(seed=i,arm=a,surface=x["proof"]["surface"],model=x["proof"]["models"][a],
                 deck=DECK,program=pin(code()),original=x["stamp"],repeat=y["stamp"],replayed=round(high*1.e10),
                 signals=pin(signals[-len(data):]),items=pin(values),
                 ms=round(x["seconds"]*1.e3),reverse_ms=round(y["seconds"]*1.e3)))
    figures=counts.scores(runs,signals,items)
    for group,values in dict(runs=runs,signals=signals,items=items,**figures).items():
        for j in range(0,len(values),384):output(f"footlights_{group}_{j//384+1:03d}.csv",values[j:j+384])
    counts.check()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home=Path(sys.argv[1])
    if sys.argv[2]=="grade":grade(home)
    else:
        for i in (1,2,3):run(home,i,sys.argv[2])
