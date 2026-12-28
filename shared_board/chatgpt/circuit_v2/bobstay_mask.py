"""BOBSTAY. Carry earlier readings only on identical request, task and response."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bobstay_run import (ROOT,folder,config,prior,verified,cases,read,sha,pin,setup,ARMS,ASK,
                         src,record)
from bandstand_mask import rows,card,BITS,play


def ready(h,i):
    return (h/ROOT/str(i)/"route_0_repeat.json").exists()


def mask(h,i,create=False):
    d=folder(h,i)
    cfg=config(h,i)
    r,=[q for q in rows("models","pilothouse")if q["seed"]==i]
    assert cfg["package"]==r["pack"]==sha(src.folder(h,i)/"desk.pt")
    assert cfg["model"]==read(src.folder(h,i)/"speech.json")["models"]["joint"]
    table,times=verified(h,i)
    sig={};points={};new={}
    for k in rows("review","pilothouse"):
        if k["seed"]==i and k["card"]!="none":
            grade="".join(str(k[v])for v in BITS)
            assert points.setdefault(k["key"],grade)==grade
    for j,x in enumerate(cases.oldvisits(i)):
        text=table["old"][j]["complete"]["forks"]["direct"][0]["reply"]["text"]
        z=card("pagedirect"+str(j//12),j,text)
        key=pin((x["probes"]["direct"][0],z))
        sig["forward",j]=pin(z)if text else "none",key
        if text and key not in points:assert new.setdefault(key,z)==z
    order=sorted(new,key=lambda k:pin(("bobstay",i,k)))
    rank={k:n for n,k in enumerate(order,1)}
    path=d/"cards.jsonl"
    assert path==path.resolve()
    content="".join(json.dumps(dict(id=rank[k],**new[k]),ensure_ascii=False)+"\n"for k in order).encode()
    if create and not path.exists():
        with path.open("xb")as f:f.write(content)
    assert path.read_bytes()==content
    key=dict(**cfg,marks=sha(path),new=len(order),receipt=pin(table),hours=pin(times))
    print("BOBSTAY",i,len(order),"new cards",key["marks"],flush=True)
    return key,table,times,(sig,points,rank,play("direct"))


if __name__=="__main__":
    setup()
    for i in sys.argv[2:]:mask(Path(sys.argv[1]),int(i),True)
