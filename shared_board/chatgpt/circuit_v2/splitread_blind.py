"""SPLITREAD. Separate reading of all held split answers, including malformed ones."""
from pathlib import Path
import sys,random,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sparekey_live as writer
import ballotboxr_live as parent
from switchplate_live_report import recount,pin,read,sha,Lexicon,deck,LIMIT,DECK
from loom_counts import rows
from brocade_report import answer
from foundry_world import EVENTS

LABEL=("balanced","apart")


def source(h,i,label,lex):
    module=parent if label=="balanced"else writer
    a="need"
    k="ballotboxrlive"if module is parent else "sparekeylive"
    folder=module.place(h,i,a)
    assert folder.resolve()==folder
    x,y=(read(folder/(u+".json"))for u in ("exam","repeat"))
    z=x["proof"]
    row,=[v for v in rows("runs",k)if v["seed"]==i and v["arm"]==a]
    assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]==row["exam"]
    assert row["repeat"]==sha(folder/"repeat.json")and z["code"]==module.code()
    assert z["deck"]==DECK and z["limit"]==LIMIT and z["model"]["model"]==row["model"]
    data=[w for w in rows("items",k)if w["seed"]==i and w["arm"]==a]
    assert pin(data)==row["items"]
    for w,p in zip(data,recount(i,a,z,lex),strict=True):
        assert all(w[t]==v for t,v in p.items())
    for v in data:
        if v["panel"]!="split"or v["deck"]!="fresh":continue
        j=v["j"]
        u=deck()[j]
        b,n=divmod(j,12)
        t=z["data"][str(b)]["cases"]["split"]
        text=answer(t["output"],n,lex,LIMIT)
        assert v["response"]==pin(text[1])and v["attempt"]==pin(text[3])
        assert v["prompt"]==pin(u[-1]["split"])and v["target"]==u[1][u[3]]
        tool,actor,site=u[6][0]
        card=dict(person=actor,place=site,switch=tool,required=EVENTS[v["target"]].result,story=text[0])
        yield label,j,card,v


def collect(h,i):
    lex=Lexicon(h,i)
    table=[r for a in LABEL for r in source(h,i,a,lex)]
    assert [(a,j)for a,j,u,v in table]==[(a,j)for a in LABEL for j in range(48,96)]
    keyed={pin(r):r for a,j,r,v in table}
    cards=list(sorted(keyed))
    random.Random(2840223+i*7151).shuffle(cards)
    index={v:j+1 for j,v in enumerate(cards)}
    order=[dict(num=index[key],**keyed[key])for key in cards]
    return order,[(a,j,index[pin(r)],v)for a,j,r,v in table]


def folder(h):
    root=h/"v2splitreader28"
    assert root.resolve()==root and not any((v/".git").exists()for v in root.parents)
    return root


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    h=Path(sys.argv[1])
    for k in sys.argv[2:]:
        i=int(k)
        packet,_=collect(h,i)
        dst=folder(h)
        dst.mkdir(exist_ok=True)
        path=dst/f"cards{i}.jsonl"
        assert path.resolve()==path
        text="".join(json.dumps(u,ensure_ascii=True,separators=(",",":"))+"\n"for u in packet)
        if path.exists():assert path.read_text(encoding="ascii")==text
        else:
            with path.open("x",encoding="ascii",newline="")as f:f.write(text)
        print(i,len(packet),pin(packet),flush=True)
