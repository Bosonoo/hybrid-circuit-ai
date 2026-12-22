"""LASTCLAUSE. Replay the ordered reader at alternative sampling boundaries."""
from pathlib import Path
import sys
import csv
import json
import io
import hashlib
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lastclause_cases as c
import validity_scores as src
import flyleafr_cell as cell

ROOT=src.ROOT
REC=ROOT/"lastclause_synthetic_ids.json"
MODES=("whole","punctuation","even","pieces","bare")


def export():
    from tokenizers import Tokenizer
    from report import DATA
    p=DATA/"v2books/edition1/alphabet.json"
    tok=Tokenizer.from_file(str(p))
    marks=[j+8 for j in range(4088) if tok.decode([j]).rstrip().endswith((".","?","!"))]
    ids=[[v+8 for v in tok.encode(s).ids] for s in c.contents()]
    data=dict(course=c.lock(),alphabet=hashlib.sha256(p.read_bytes()).hexdigest(),marks=marks,sequences=ids)
    blob=json.dumps(data,separators=(",",":"))+"\n"
    if REC.exists():
        assert REC.read_text(encoding="utf8")==blob
    else:
        with REC.open("x",encoding="utf8",newline="\n") as f:
            f.write(blob)


def trace(model,ids,marks):
    components=[]
    drives=[]
    punctuation=[]
    for n,(k,u) in enumerate(cell.terms(ids,"ordered"),1):
        components.append(float(model.w[k]@u))
        x=sum(components)  # Match the original contact, including Python compensated summation.
        drives.append(float(np.tanh(model.bias+x/np.sqrt(n))))
        if k in marks or n==len(ids):
            punctuation.append(n)
    assert drives[-1]==model.drive(ids)
    return drives,punctuation


def sample(d,ends):
    assert ends[-1]==len(d) and sorted(set(ends))==ends and min(ends)>=1
    even=[(len(d)*n+len(ends)//2)//len(ends) for n in range(1,len(ends)+1)]
    assert len(set(even))==len(ends) and even[-1]==len(d)
    return dict(whole=d[-1],punctuation=max(d[k-1] for k in ends),
                even=max(d[k-1] for k in even),pieces=max(d))


def model():
    original=src.tape()
    course=c.source.prev.decks()[0]
    fit=cell.fit([(original[s],y) for s,y in course],"ordered")
    return cell.Charge(fit),c.signature(fit)


def generate():
    p=json.loads(REC.read_bytes())
    assert p["course"]==c.lock()
    assert p["alphabet"]==json.loads(src.TOKENS.read_bytes())["alphabet"]
    codes=dict(zip(c.contents(),p["sequences"],strict=True))
    weight,stamp=model()
    data={}
    for msg,ids in codes.items():
        d,r=trace(weight,ids,p["marks"])
        data[msg]=sample(d,r)
    return calculate(data,stamp,hashlib.sha256(REC.read_bytes().replace(b"\r\n",b"\n")).hexdigest())


def calculate(d,stamp,source):
    rows=[]
    scores=[]
    for name in MODES:
        def score(text,stem=None):
            if name=="bare":
                return d[text if stem is None else stem]["whole"]
            return d[text][name]
        def pair(k,j,x,y,suffix="",l=0):
            a=score(x+suffix,x)
            b=score(y+suffix,y)
            base=d[x]["whole"]
            r=dict(mode=name,test=k,j=j,tail=l,equal=int(c.equal(x,y)),
                  positive=a,negative=b,found=int(a>0),false_alarm=int(b>0),
                  joint=int(a>0>=b),lost=int(base>0>=a),gained=int(base<=0<a))
            rows.append(r)
            return r
        heads=[]
        ends=[]
        withdrawn=[]
        order=[]
        for j,(x,y) in enumerate(c.tests()):
            block=[pair("suffix",j,x,y,s,l) for l,s in enumerate(c.EXTRA)]
            heads.append(block[0])
            ends.append(int(all(r["joint"] for r in block)))
            if block[0]["equal"]:
                order.append(ends[-1])
            # The withdrawal changes the meaning. Even the bare diagnostic must read it.
            withdrawn.append(int(score(x+c.UNDO)>0))
            rows.append(dict(mode=name,test="withdraw",j=j,tail=-1,equal=0,positive=0.,
                negative=score(x+c.UNDO),found=0,false_alarm=withdrawn[-1],joint=0,lost=0,gained=0))
        history=[pair(group,j,x,y) for j,(group,x,y) in enumerate(c.prior())]
        for j,q in enumerate(c.IDLE):
            v=score(q)
            rows.append(dict(mode=name,test="idle",j=j,tail=-1,equal=0,positive=0.,negative=v,
                       found=0,false_alarm=int(v>0),joint=0,lost=0,gained=0))
        part=[r for r in rows if r["mode"]==name and r["test"]=="suffix"]
        ordinary=[r for r in part if r["tail"]>0]
        scores.append(dict(mode=name,model=stamp,source=source,base=sum(t["joint"] for t in heads),
            stable=sum(ends),equal_n=len(order),equal_ok=sum(order),introduced=sum(t["gained"] for t in ordinary),
            lost=sum(t["lost"] for t in ordinary),missed=sum(1-t["found"] for t in part),
            false_alarms=sum(t["false_alarm"] for t in part),neutral=sum(score(x)>0 for x in c.IDLE),
            revoked=sum(withdrawn),long=history[0]["joint"],desk=sum(v["joint"] for v in history[1:])))
    ref,p,e=scores[:3]
    ok=int(p["stable"]>=max(72,ref["stable"]+12,e["stable"]+8) and p["neutral"]<=2
           and p["revoked"]<=ref["revoked"] and p["long"])
    for s in scores:
        s["decision"]=ok
    return dict(trials=rows,summary=scores)


def publish(write):
    z=generate()
    for table,rows in z.items():
        dst=ROOT/("lastclause_"+table+".csv")
        x=io.StringIO()
        w=csv.DictWriter(x,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        blob=x.getvalue()
        assert len(blob)<910000
        if write:
            dst.write_text(blob,encoding="utf8",newline="\n")
        assert dst.read_text(encoding="utf8")==blob
    for r in z["summary"]:
        print(*(r[k] for k in "mode base stable lost missed false_alarms neutral revoked long desk decision".split()))


if __name__=="__main__":
    if "--build" in sys.argv:
        export()
    publish("--build" in sys.argv)
