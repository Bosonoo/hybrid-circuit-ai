"""PAIRWORK retention. Keep the existing OPENHOUSE masked judgements on exact prior matches."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worksheet_retention as baseline
import pairwork_retention as run
import openhouse_mask as review
from openhouse_run import fresh,hear,pin,sha,setup,indices,look,verify,PANELS
from pairwork_run import ARMS as NEW,folder
from worksheet_run import folder as previous
ARMS=("balanced",*NEW)
from openhouse_counts import BITS,rows


def marked(i):
    old=review.known(i)
    for l in rows("lines","worksheetprior"):
        if l["seed"]==i and l["rank"]:
            bits=str(l["natural"])+str(l["useful"])
            assert old[0].setdefault(l["card"],bits)==bits
    for v in rows("original","worksheetprior"):
        if v["seed"]==i and v["signature"]!="none":
            s="".join(str(v[k])for k in BITS)
            assert old[1].setdefault(v["signature"],s)==s
    return old


def gather(h,i,many,write=False):
    assert many==3
    old=marked(i)
    books,tags,authors={},{},{}
    items=({}, {})
    for a in ARMS[:many]:
        origin=baseline if a=="balanced"else run
        d=origin.room(h,i,a)
        model=verify(d/"model.json")
        assert model["arm"]==a and model["seed"]==i and model["code"]==sha(Path(origin.__file__))
        source=verify((previous if a=="balanced" else folder)(h,i)/a/"answers"/"model.json")
        assert all(source[k]==model[k]for k in ("seed","arm","model","original","fit"))
        if a!="balanced":
            assert model["shared"]==sha(Path(run.earlier.__file__))and model["training"]==source["training"]
        assert model["fresh"]==fresh.audit()and model["earlier"]==run.t.cases.audit()
        authors[a]=model
        for p in PANELS:
            side=int(p=="desk")
            for n in indices(p):
                v,w=[look(d,model,p,n,part)for part in ("exam","repeat")]
                assert v["proof"]==w["proof"]
                data=v["proof"]["data"]
                if p!="desk"and n%2:assert books[a,p,n-1][0]["proof"]["data"]["log"][:3]==data["log"][:3]
                for k,example in review.extract(i,p,n,data):
                    key="none"
                    if example is not None:
                        key=pin(example)
                        if key not in old[side]:
                            assert a!="balanced"
                            assert items[side].setdefault(key,example)==example
                    tags[a,p,n,k]=key
                books[a,p,n]=v,w
    dest=folder(h,i)/("prior_"+str(many))
    assert dest.resolve()==dest
    if write:dest.mkdir(exist_ok=True)
    else:assert all((dest/(k+".jsonl")).exists()for k in ("cards","stories"))
    files=[review.cards(dest,i,q,x)for q,x in zip(("cards","stories"),items,strict=True)]
    return authors,books,tags,old,files


if __name__=="__main__":
    setup()
    gather(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),True)
