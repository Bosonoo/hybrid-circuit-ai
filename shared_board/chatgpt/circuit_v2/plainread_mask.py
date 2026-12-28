"""PLAINREAD. Extract only the shuffled visible task, intended role and actual reply."""
from pathlib import Path
import sys,json,random,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
from midscene_tests import ALL,PANELS,batches,tests,plan
from plotpoint_view import packet,Lexicon,pin
from loom_counts import rows


def source(h,i,a,lex):
    root=h/"v2midsceneread28"/(a+str(i))
    files=[root/(key+".json")for key in ("exam","repeat")]
    assert all(x.resolve()==x and x.is_file()for x in files)
    r,s=[x.read_bytes()for x in files]
    x,y=json.loads(r),json.loads(s)
    z=x["proof"]
    cert,=[v for v in rows("hands","midscene")if (v["seed"],v["arm"])==(i,a)]
    assert z==y["proof"]and x["stamp"]==y["stamp"]==pin(z)==cert["exam"]
    assert hashlib.sha256(s).hexdigest()==cert["repeat"]
    assert (z["seed"],z["arm"],z["tests"])==(i,a,plan(i))
    assert cert["model"]==z["model"]["model"]and cert["script"]==pin(z["code"])
    data=[v for v in rows("tools","midscene")if (v["seed"],v["arm"])==(i,a)]
    assert len(data)==424 and pin(data)==cert["tools"]
    receipts={(v["panel"],v["j"],v["k"]):v for v in data}
    assert len(receipts)==len(data)
    for g,(p,ids,n,count)in zip(z["physical"],batches(i),strict=True):
        assert (g["panel"],g["ids"],g["count"],len(g["turns"]))==(p,ids,n,count)
        role=tests(i,p)
        for k,tm in enumerate(g["turns"]):
            assert tm["cue"]==pin([role[j]["turns"][k][1]for j in ids])
            for index,j in enumerate(ids[:n]):
                t=role[j]
                name,question=t["turns"][k][:2]
                if name!="story":continue
                tool,actor,site=t["roles"][0]
                text,pieces,end,attempt,route,bad=packet(tm["answer"],index,lex)
                v=receipts[p,j,k]
                assert v["story"]==1 and v["question"]==pin(question)and v["role"]==pin(t["roles"])
                assert (v["produced"],v["attempt"],v["route"])==(pin(pieces),pin(attempt),pin(route))
                assert (v["amount"],v["ended"],v["bad"])==(len(pieces),int(end),bad)
                yield a,p,j,k,dict(person=actor,place=site,tool=tool,request=question,story=text),v


def collect(h,i):
    assert i in (1,2,3)
    lex=Lexicon(h,i)
    table=[r for a in ALL for r in source(h,i,a,lex)]
    assert len(table)==120
    assert len({(a,p,j)for a,p,j,k,r,v in table})==120
    hashed={pin(r):r for a,p,j,k,r,v in table}
    order=sorted(hashed)
    random.Random(2329851+i*8297).shuffle(order)
    index={v:k+1 for k,v in enumerate(order)}
    cards=[dict(num=index[key],**hashed[key])for key in order]
    return cards,[(a,p,j,k,index[pin(r)],v)for a,p,j,k,r,v in table]


def folder(h):
    root=h/"v2plainread28"
    assert root.resolve()==root and not any((v/".git").exists()for v in root.parents)
    return root


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    h=Path(sys.argv[1])
    for k in sys.argv[2:]:
        i=int(k)
        cards,_=collect(h,i)
        dst=folder(h)
        dst.mkdir(exist_ok=True)
        path=dst/f"cards{i}.jsonl"
        assert path.resolve()==path
        text="".join(json.dumps(u,ensure_ascii=True,separators=(",",":"))+"\n"for u in cards)
        if path.exists():assert path.read_text(encoding="ascii")==text
        else:
            with path.open("x",encoding="ascii",newline="")as f:f.write(text)
        print("PLAINREAD",i,len(cards),pin(cards),flush=True)
