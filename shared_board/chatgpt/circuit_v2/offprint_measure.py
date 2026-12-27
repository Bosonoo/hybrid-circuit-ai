"""OFFPRINT. No changes to the model, observations, interventions or comparison rule."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import offprint_fit as fit
import crossfade_measure as original
from offprint_fit import (DECK,ARMS,torch,c,prev,sha,pin,save,read,fingerprint,resources,path)
from crossfade_measure import apply,mark
from report import output


def scripts():return dict(fit.scripts(),offprint_measure=sha(Path(__file__)),source=sha(Path(original.__file__)))


@torch.no_grad()
def measure(home,i,phase):
    start=time.monotonic()
    resources(home,start)
    deck=c.deck()
    assert pin(deck)==DECK and len(deck)%24==0
    # Later panels interleave groups of four and three singles. Keep each
    # opposing pair in one batch and write results in original deck order.
    tags=("lines","easy","phrasing")
    indices=sorted(range(len(deck)),key=lambda j:
        (0,deck[j]["panel"],deck[j]["j"],deck[j]["part"])if deck[j]["panel"]in tags else (1,j))
    assert sorted(indices)==list(range(len(deck)))
    s=prev.get_surface(home,i)
    backward=phase=="repeat"
    def order(t):return list(t)[::-1]if backward else list(t)
    for arm in order(ARMS):
        d=path(home,i,arm)
        model,end=fit.load(home,i,arm)
        stamp=fingerprint(model.state_dict())
        f=d/(phase+".json")
        assert fingerprint(s.body)==end["cfg"]["surface"]
        temp=time.monotonic()
        data={}
        for n in order(range(0,len(deck),24)):
            jj=order(indices[n:n+24])
            group=[deck[j]for j in jj]
            # Current text only. There are no options or topic indices in apply.
            mass=apply(model,s,group,arm.split("_")[1])
            for u,j in enumerate(jj):
                length=len(c.word.findall(group[u]["line"]))
                data[j]=mass[u,:,:length+1].tolist()
        assert fingerprint(model.state_dict())==stamp
        proof=dict(seed=i,arm=arm,writer=end["cfg"]["writer"],model=stamp,surface=fingerprint(s.body),deck=DECK,
                   training=sha(d/"fit.json"),scripts=scripts(),values=[data[j]for j in range(len(deck))])
        receipt=dict(proof=proof,digest=pin(proof),seconds=time.monotonic()-temp)
        if f.exists():assert read(f)["proof"]==proof
        else:save(f,receipt)
        if backward:check(read(d/"exam.json"),receipt)
        print("OFFPRINT",i,arm,phase,pin(proof)[:12],flush=True)
    resources(home,start)


def check(x,y):
    left,right=x["proof"],y["proof"]
    assert x["digest"]==pin(left)and y["digest"]==pin(right)
    assert {k:v for k,v in left.items()if k!="values"}=={k:v for k,v in right.items()if k!="values"}
    assert left["scripts"]==scripts()and left["deck"]==DECK
    gap=[0.]*5
    rows=[]
    for q,a,b in zip(c.deck(),left["values"],right["values"],strict=True):
        output={}
        for p,prefix in enumerate(("","cut_","swap_","off_","donor_")):
            z=mark(q,a[p])
            t=mark(q,b[p])
            assert all(z[k]==t[k]for k in ("desired","hit","top","majority"))
            gap[p]=max(gap[p],max(abs(u-v)for u,v in zip(a[p],b[p],strict=True)))
            if p==4:
                assert (t["wrong"]>50000000)==(z["wrong"]>50000000)
            if p==0:output.update(z)
            else:output.update({prefix+k:z[k]for k in ("hit","mass","top","majority","null","reject","wrong")})
        rows.append(dict(seed=left["seed"],arm=left["arm"],**output,exam=pin(a),again=pin(b)))
    assert max(gap)<.00002
    return rows,gap


def grade(home):
    import offprint_counts as count
    table=dict(fits=[],steps=[],items=[])
    for i in (1,2,3):
        for a in ARMS:
            d=path(home,i,a)
            model,end=fit.load(home,i,a)
            entry=end["cfg"]
            x,y=[read(d/(k+".json"))for k in ("exam","repeat")]
            p=x["proof"]
            assert (p["seed"],p["arm"],p["model"],p["writer"])==(i,a,fingerprint(model.state_dict()),entry["writer"])
            assert p["training"]==sha(d/"fit.json")
            items,gap=check(x,y)
            steps=[dict(seed=i,arm=a,j=v["j"],ok=v["ok"],top=v["top"],grad=round(1.e8*v["grad"]),
                        loss=round(1.e8*v["loss"]),n=v["n"],width=v["width"],model=v.get("model","skip"),
                        opt=v.get("optimizer","skip"))for v in end["rows"]]
            table["steps"].extend(steps)
            table["items"].extend(items)
            table["fits"].append(dict(seed=i,arm=a,writer=p["writer"],surface=p["surface"],
                parent=entry["parent"],code=pin(p["scripts"]),deck=DECK,course=entry["practice"],config=pin(entry),coeff=entry["total"],
                live=entry["live"],padded=entry["padded"],initial=entry["first"],model=p["model"],checkpoint=end["mark"]["file"],
                receipt=p["training"],trace=pin(steps),replay=end["replay"],exam=x["digest"],reverse=y["digest"],
                items=pin(items),mass=round(1.e10*gap[0]),cut=round(1.e10*gap[1]),swap=round(1.e10*gap[2]),
                off=round(1.e10*gap[3]),exchange=round(1.e10*gap[4]),
                fit_ms=round(end["seconds"]*1000),test_ms=round(1000*x["seconds"]),replay_ms=round(1000*y["seconds"])))
    table.update(count.total(**table))
    for suffix,rows in table.items():
        for j in range(0,len(rows),384):output(f"offprint_{suffix}_{j//384+1:03d}.csv",rows[j:j+384])
    count.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home=Path(sys.argv[1])
    if sys.argv[2]=="grade":grade(home)
    else:
        assert sys.argv[2]in ("exam","repeat")
        for k in sys.argv[3:]:measure(home,int(k),sys.argv[2])
