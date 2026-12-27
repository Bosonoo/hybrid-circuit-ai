"""HEADLINE. Fixed receiver state, exchange across utterances of the same intent."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crossfade_measure as prior
from crossfade_measure import fit,ARMS,torch,prev,sha,pin,save,read,fingerprint
from headline_cases import deck,FORMS,MODES,word
from loom_counts import rows,buckets
DECK="c7aeeb16bd5106db4267f97e886410ea592d4d0cb26e3e0e31c2fb3608db6a63"
TOL=2.e-5


def scripts():
    return dict(prior.scripts(),**{k:sha(Path(__file__).with_name(k+".py"))for k in ("headline_cases","headline_run")})


def path(home,i,a):
    assert i in (1,2,3)and a in ARMS
    d=home/"v2headline28"/str(i)/a
    assert d==d.resolve()and all(not (x/".git").exists()for x in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def watch(home,start):
    assert time.monotonic()-start<3600 and shutil.disk_usage(home).free>=17*2**30
    assert sum(x.stat().st_size for x in (home/"v2headline28").rglob("*")if x.is_file())<2**30


def score(net,surface,batch):
    instructions=[u["line"]for u in batch]
    x,valid,_,edges=fit.cell.material(surface,instructions)
    x=torch.cat((x,edges),2)
    ix={(q["j"],q["form"],q["part"]):j for j,q in enumerate(batch)}
    assert len(ix)==len(batch)
    original=net(x,valid)
    assert torch.equal(original,net(x,valid,donor=torch.arange(len(x))))
    replies=[original]
    for form in (*FORMS,-1):
        donor=torch.tensor([ix[q["j"],form if form>=0 else 1,q["part"]^(2 if form<0 else 0)]for q in batch])
        y=net(x,valid,donor=donor)
        own=donor==torch.arange(len(x))
        assert torch.equal(y[own],original[own])
        replies.append(y)
    result=torch.stack(replies,1).softmax(2)
    assert torch.isfinite(result).all()and torch.allclose(result.sum(2),torch.ones_like(result[:,:,0]),atol=1.e-6)
    return result


def compare(x,y):
    assert pin(x["proof"])==x["stamp"]and pin(y["proof"])==y["stamp"]
    a,b=x["proof"],y["proof"]
    assert {k:v for k,v in a.items()if k!="values"}=={k:v for k,v in b.items()if k!="values"}
    assert a["scripts"]==scripts()and a["deck"]==DECK
    mx=0.
    output=[]
    for q,v,w in zip(deck(),a["values"],b["values"],strict=True):
        assert v[q["form"]+1]==v[0]and w[q["form"]+1]==w[0]
        row={k:q[k]for k in ("j","form","part","source")}
        for key,first,second in zip(MODES,v,w,strict=True):
            assert len(first)==len(word.findall(q["line"]))+1
            mx=max(mx,max(abs(e-f)for e,f in zip(first,second,strict=True)))
            u,z=prior.mark(q,first),prior.mark(q,second)
            for field in ("top","hit","desired","reject","null","majority"):
                assert u[field]==z[field],(row,key,field)
            row.update({key+"_"+k:u[k]for k in ("top","hit","mass","wrong","majority")})
        output.append(dict(seed=a["seed"],arm=a["arm"],**row,case=pin(q),normal=pin(v),again=pin(w)))
    assert mx<=TOL
    return output,mx


@torch.no_grad()
def run(home,i,phase):
    start=time.monotonic()
    watch(home,start)
    refs=buckets(rows("fits","crossfade"),"seed","arm")
    assert pin(deck())==DECK
    s=prev.get_surface(home,i)
    order=lambda seq:list(seq)[::-1]if phase=="repeat"else list(seq)
    for a in order(ARMS):
        d=path(home,i,a)
        f=d/(phase+".json")
        fixed,=refs[i,a]
        network,record=fit.load(home,i,a)
        assert fixed["model"]==fingerprint(network.state_dict())and fixed["surface"]==fingerprint(s.body)
        assert fixed["checkpoint"]==record["mark"]["file"]and fixed["receipt"]==sha(fit.path(home,i,a)/"fit.json")
        values={}
        for k in order(range(0,len(deck()),32)):
            idx=order(range(k,k+32))
            group=[deck()[j]for j in idx]
            scores=score(network,s,group)
            for z,j in enumerate(idx):
                values[j]=scores[z,:,:1+len(word.findall(group[z]["line"]))].tolist()
        assert fixed["model"]==fingerprint(network.state_dict())
        proof=dict(seed=i,arm=a,source=pin(fixed),deck=DECK,scripts=scripts(),values=[values[k]for k in range(len(deck()))])
        v=dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-start)
        if f.exists():assert read(f)["proof"]==proof
        else:save(f,v)
        if phase=="repeat":compare(read(d/"exam.json"),v)
        print("HEADLINE",i,a,phase,v["stamp"][:12],round(v["seconds"],1),flush=True)
        watch(home,start)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert sys.argv[2]in ("exam","repeat")
    for n in sys.argv[3:]:run(Path(sys.argv[1]),int(n),sys.argv[2])
