"""PROSCENIUM. Recover identical earlier decisions, hide the training dose and visit order on new cards."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from proscenium_run import (ARMS,COURSES,cases,pin,sha,folder,proof,path,ROOT,DECK,code,TOTAL,setup)
from proscenium_batch import validated
from bandstand_mask import card,BITS,rows


def ready(h,i):
    d=h/ROOT/str(i)
    return all(path(d,c,ARMS[0],0,True).is_file()for c in COURSES)


def earlier(i):
    out={}
    def add(key,v):
        if key in ("none",""):return
        mark="".join(str(v[b])for b in BITS)
        assert len(mark)==5 and set(mark)<={"1","0"}and out.setdefault(key,mark)==mark
    for r in rows("review","pilothouse"):
        if r["seed"]==i:add(r["card"],r)
    marks={r["card"]:r for r in rows("marks","repertoryfinal")if r["seed"]==i}
    for r in rows("stories","repertoryfinal"):
        if r["seed"]==i and r["family"]=="study"and r["panel"]=="direct"and r["card"]:
            add(r["signature"],marks[r["card"]])
    return out


def mask(h,i,create=False):
    d=folder(h,i);rec=proof(h,i)
    assert sha(d/"desk.pt")==rec["sha"]
    old=earlier(i)
    assert old
    labels={};hidden={};receipts={};runs=[]
    for course in COURSES:
        for arm in ARMS:
            u,digest=validated(h,i,course,arm)
            receipts[course,arm]=u
            runs.append(dict(seed=i,course=course,arm=arm,actor=digest,exam_ms=sum(v["exam"]for v in u),
                        repeat_ms=sum(v["repeat"]for v in u),answers=pin(u)))
            for n,(x,record)in enumerate(zip(cases.deck(i),u,strict=True)):
                text=[q["reply"]["text"]for q,(k,_)in zip(record["output"]["history"],x["turns"],strict=True)
                           if k=="story"]
                assert len(text)==int(x["scene"]!="cancel")
                key="none"
                if text and text[0]:
                    item=card("pagedirect"+str(x["j"]//12),x["j"],text[0])
                    key=pin(item)
                    if key not in old:assert hidden.setdefault(key,item)==item
                labels[course,arm,n]=key
    order=sorted(hidden,key=lambda k:pin((i,"proscenium",k)))
    ranks={v:j for j,v in enumerate(order,1)}
    content="".join(json.dumps(dict(id=ranks[k],**hidden[k]),ensure_ascii=False)+"\n"for k in order).encode("utf8")
    dest=d/"cards.jsonl"
    assert dest==dest.resolve()
    if create and not dest.exists():
        with dest.open("xb")as out:out.write(content)
    assert content==dest.read_bytes()
    info=rec["cfg"]
    identity=dict(seed=i,package=rec["sha"],size=rec["size"],parent=info["parent"],n=TOTAL,deck=DECK,
                    before=info["prior"],after=info["writer"],steps=info["steps"],lesson=info["course"],
                    command=info["added"],changed=info["count"],model=pin(info),code=pin(code()),
                    history=pin(runs),new=len(ranks),cards=sha(dest))
    print("PROSCENIUM",i,"new readings",len(ranks),identity["cards"],flush=True)
    return identity,runs,receipts,(old,labels,ranks)


if __name__=="__main__":
    setup()
    for seed in sys.argv[2:]:
        h=Path(sys.argv[1])
        assert ready(h,int(seed))
        mask(h,int(seed),True)
