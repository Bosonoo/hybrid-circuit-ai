"""DESKPRINT. Check complete submitted and interrupted long starts against private streams."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json
import sys
import time
import numpy as np
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
from imprint import lp,matches,positions,recover,digest,VOCAB,words
from longview_audit import checked,BATCH,CODE
from spindle_pack import unpack
from authorsdesk_cases import ACTORS,lock,signature

TRACK=("refrain","orchard","longview","autograph","scriptorium")
WIDER=("books","spindle")
ALL=TRACK+WIDER
SCOPE=dict(active=TRACK,library=TRACK+("books",),earlier=("refrain","orchard","spindle"),wide=ALL)
UNITS=("deskprint","imprint","letterprint","longview_audit","spindle_pack","authorsdesk_cases")


def get(p):
    return json.loads(p.read_bytes())


def folder(h,i,batch):
    assert batch in ("first","pair","full","final")
    return h/("v2deskprint"+batch+str(i))


def names(batch):
    actors=ACTORS if batch=="final" else ("onceballadlarge",)
    for a in actors:
        count={"first":1,"pair":2,"full":4,"final":4}[batch]
        for k in range(count):
            yield a,k//2,k%2


def key(a,j,d):
    return a+"_"+str(j)+"_"+str(d)


def rows(h,i,batch,load=get):
    queries={}
    checks={}
    for a,j,d in names(batch):
        p=h/("v2authorsdesk"+a+str(i))
        cfg=load(p/"settings.json")
        assert cfg["lock"]==lock() and cfg["actor"]==a and cfg["seed"]==i
        method=load(p/"method.json")
        assert method["config"]==digest(p/"settings.json")
        q=p/("visit%d_%d_intro.json"%(j,d))
        fields=load(q)
        assert fields["method"]==digest(p/"method.json")
        assert fields["case"]==j and fields["draw"]==d and fields["part"]=="intro"
        b=q.with_suffix(".private")
        r=fields["record"]
        assert fields["body"]==digest(b)==r["output"]
        sentence=b.read_bytes().decode("ascii")
        assert len(sentence)==r["ink"]
        k=key(a,j,d)
        queries[k]=lp.words(sentence)
        assert words(sentence)==queries[k]
        checks[k]=dict(input=digest(q),body=digest(b),words=len(queries[k]),chars=len(sentence),
                     submitted=r["submitted"],complete=r["complete"],opened=r["opened"],ticks=r["ticks"])
    return queries,checks


def evidence(h,i,k):
    assert k in ALL
    if k=="books":
        return signature(list(lp.EXPECTED)),lp.corpus(h)
    if k=="longview":
        stream,info,_=checked(h,i)
        training=info["data"]
    else:
        p=h/("v2"+k+"data"+str(i))
        cfg=get(p/"settings.json")
        assert cfg["alphabet"]==VOCAB and cfg["seed"]==i
        b=p/("independent.u16" if k=="autograph" else "stream.u16")
        training=cfg["schedule"]["independent"]["stream"] if k=="autograph" else (
                   cfg["stream"] if k=="scriptorium" else cfg["sha256"])
        assert digest(b)==training
        stream=np.fromfile(b,dtype="<u2").reshape(BATCH,-1)
    assert sha256(stream.tobytes()).hexdigest()==training
    v=h/"v2books/edition1/alphabet.json"
    assert digest(v)==VOCAB
    codec=Tokenizer.from_file(str(v))
    return training,(lp.words(t) for row in stream for role,t in unpack(row&CODE,codec))


def write(p,y):
    if not p.exists():
        temp=p.with_suffix(".pending")
        with temp.open("x",encoding="ascii") as f:
            json.dump(y,f,sort_keys=True,allow_nan=False)
        temp.replace(p)
    assert get(p)==y


def code():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in UNITS}


def stats(counts):
    hits=lp.coverage(counts)
    n=len(counts)
    match=matches(counts)
    return dict(**match,after900=sum(hits[900:]),last100=sum(hits[-100:]),
                qualified=int(n>=1200 and 20*sum(hits)<=3*n and match["longest"]<32))


def self_match(seq):
    # Strictly earlier, nonoverlapping source. A word cannot match itself.
    bank={}
    spans=[0]*len(seq)
    for j in range(len(seq)-7):
        k=tuple(seq[j:j+8])
        used=bank.setdefault(k,[])
        for first in used:
            available=min(len(seq)-j,j-first)
            if available<8:
                break
            n=8
            while n<available and seq[first+n]==seq[j+n]:
                n+=1
            spans[j]=max(n,spans[j])
        used.append(j)
    return spans


def combine(queries,table):
    out={}
    for k,seq in queries.items():
        scans={s:recover(table[s]["rows"][k],len(seq)) for s in ALL}
        for name,which in SCOPE.items():
            scans[name]=list(map(max,zip(*(scans[t] for t in which))))
        twin=k[:-1]+str(1-int(k[-1]))
        if twin in queries:
            scans["twin"]=lp.spans({k:seq},[queries[twin]])[0][k]
        scans["internal"]=self_match(seq)
        out[k]={name:stats(c) for name,c in scans.items()}
    return out


def run(h,i,batch):
    path=folder(h,i,batch)
    path.mkdir(exist_ok=True)
    queries,controls=rows(h,i,batch)
    cfg=dict(protocol=lock(),seed=i,batch=batch,checks=controls,code=code(),alphabet=VOCAB)
    write(path/"settings.json",cfg)
    t=time.monotonic()
    table={}
    for k in ALL:
        inp,source=evidence(h,i,k)
        p=path/(k+".json")
        if not p.exists():
            spans,num,total=lp.spans(queries,source)
            packed={name:positions(x) for name,x in spans.items()}
            assert all(recover(v,len(queries[q]))==spans[q] for q,v in packed.items())
            write(p,dict(config=digest(path/"settings.json"),source=inp,turns=num,words=total,rows=packed))
        x=get(p)
        assert x["config"]==digest(path/"settings.json") and x["source"]==inp
        table[k]=x
        print(k,x["turns"],x["words"],round(time.monotonic()-t,1),flush=True)
        del source
    measures=combine(queries,table)
    write(path/"result.json",dict(config=digest(path/"settings.json"),records=measures,
                        scans={k:digest(path/(k+".json")) for k in ALL}))
    for q,data in measures.items():
        print(q,len(queries[q]),[(k,data[k]["match8"],data[k]["longest"])
                for k in ("active","library","wide","internal")],flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
