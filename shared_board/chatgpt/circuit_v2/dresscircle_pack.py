"""DRESSCIRCLE. Anonymous whole texts and roles. Private local data only."""
from pathlib import Path
import sys,json,shutil,time
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from repertory_scores import visit_rows,stories,read,sha,pin,place,code,PUBLIC,LIMIT,practice
from loom_counts import rows
from playroom_trials import play
ARMS=("last","full")


def private(h,i,b):
    assert i in (1,2,3)and b in (2,3)
    assert h==h.resolve()and h.is_dir()
    d=h/"v2dresscircle28"
    assert d==d.resolve()and not any((x/".git").exists()for x in (d,*d.parents))
    return d/f"cards{i}{b}.jsonl"


def pack(h,i,b,save=False):
    t=time.monotonic()
    lex=practice.Lexicon(h,i)
    def filter_rows(series):
        return [r for r in rows(series,"repertory")if r["seed"]==i and r["cycle"]==b]
    records=filter_rows("runs")
    visits=filter_rows("visits")
    assert len(records)==2
    pool={};ids=[]
    for a in ARMS:
        d=place(h,i,a,b)
        x,y=[read(d/(k+".json"))for k in ("exam","repeat")]
        r,=[v for v in records if v["arm"]==a]
        z=x["proof"]
        assert (z["seed"],z["arm"],z["cycle"])==(i,a,b)
        assert pin(z)==r["exam"]==x["stamp"]==y["stamp"]and y["proof"]==z
        assert z["code"]==code()and sha(d/"repeat.json")==r["repeat"]and z["limit"]==LIMIT
        data=list(visit_rows(i,a,b,z,lex))
        assert pin(data)==r["visits"]and data==[u for u in visits if u["arm"]==a]
        with patch.object(stories,"PANELS",PUBLIC),patch.object(stories,"EARLIER",()):
            work=list(stories.examine(i,a,dict(challenge=z["deck"],trials=z["free"]),lex,pool))
        for v in work:
            p,j=v["panel"],v["j"]
            q=play(p)[j]
            assert pin(q)==v["prompt"]
            ids.append(dict(seed=i,cycle=b,arm=a,panel=p,j=j,signature=v["signature"],exam=r["exam"]))
    # Deterministic mask independent of the type of text and its grade.
    path=private(h,i,b)
    keys=sorted(pool,key=lambda k:pin(("dresscircle",i,b,k)))
    assert len(keys)<=144
    slots={k:n for n,k in enumerate(keys,1)}
    for v in ids:
        v["card"]=slots.get(v["signature"],0)
        assert bool(v["card"])==(v["signature"]!="none")
    assert len(ids)==192
    content="".join(json.dumps(dict(id=slots[k],**pool[k]),ensure_ascii=False)+"\n"for k in keys).encode()
    if save and not path.exists():
        assert shutil.disk_usage(h).free>17*2**30+len(content)and len(content)<=200*2**20
        path.parent.mkdir(exist_ok=True)
        with path.open("xb")as out:out.write(content)
    assert time.monotonic()-t<900 and path.read_bytes()==content
    stamp=dict(seed=i,cycle=b,cards=sha(path),n=len(keys),cases=pin(ids),source=pin(visits),runs=pin(records))
    print("DRESSCIRCLE",i,b,stamp["n"],stamp["cards"],stamp["cases"],round(time.monotonic()-t,2),flush=True)
    return ids,stamp


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    pack(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),True)
