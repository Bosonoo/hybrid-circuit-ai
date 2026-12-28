"""PILOTHOUSE. Same reviewer for the same text and request. Mask every new ordinary story."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pilothouse_run import folder,ARMS,DECK,TOTAL,validated,pin,read,proof,sha,code,cases,fingerprint,setup
from pilothouse_pack import ROOT
from bandstand_mask import BITS,card,rows


def ready(h,i):
    return (h/ROOT/str(i)/"parent_route_0_repeat.json").exists()


def mask(h,i,create=False):
    d=folder(h,i)
    rec=proof(h,i)
    cfg=rec["cfg"]
    assert sha(d/"desk.pt")==rec["sha"]and cfg["deck"]==DECK and cfg["n"]==TOTAL
    prev,=[r for r in rows("models","bandstand")if r["seed"]==i]
    assert prev["pack"]==cfg["parent"]and prev["model"]==cfg["writer"]
    marks={(r["panel"],r["j"]):r for r in rows("ratings","bandstand")if r["seed"]==i}
    table={};points={};extra={};sig={};n={};timing=[]
    tasks=cases.oldvisits(i)
    for arm in ARMS:
        data,times=validated(h,i,arm)
        table[arm]=data
        for j,(a,b)in enumerate(times):
            timing.append(dict(seed=i,arm=arm,n=j,exam_ms=round(1000*a),repeat_ms=round(1000*b)))
        for j,(q,x)in enumerate(zip(tasks,data["old"],strict=True)):
            panel="pagedirect"+str(j//12)
            ref=marks[panel,j%12]
            assert x["task"]==pin(q)
            text=x["forks"]["direct"][0]["reply"]["text"]
            item=card(panel,j,text)
            signature=pin(item)if text else "none"
            if arm=="parent":assert signature==ref["alternate"]
            key=pin((q["probes"]["direct"][0],item))
            sig[arm,j]=(signature,key)
            if not text:continue
            known=False
            for tag,k in (("direct_","alternate"),("","signature")):
                if signature==ref[k]:
                    bits="".join(str(ref[tag+b])for b in BITS)
                    assert points.setdefault(key,bits)==bits
                    known=True
            if not known:assert extra.setdefault(key,item)==item
    order=sorted(set(extra)-set(points),key=lambda k:pin(("pilothouse",i,k)))
    n={k:j for j,k in enumerate(order,1)}
    content="".join(json.dumps(dict(id=n[k],**extra[k]),ensure_ascii=False)+"\n"for k in order).encode()
    dest=d/"cards.jsonl"
    assert dest==dest.resolve()
    if create and not dest.exists():
        with dest.open("xb")as out:out.write(content)
    assert dest.read_bytes()==content
    scans=read(d/"speech.json")
    identity=dict(seed=i,pack=rec["sha"],size=rec["size"],n=TOTAL,extra=cfg["extra"],deck=DECK,
            code=pin(code()),parent=cfg["parent"],start=cfg["writer"],memory=cfg["adjusted"],
            program=cfg["added"],command=cfg["observer"],switch=cfg["switch"],optical=pin(scans["controls"]),
            marks=sha(dest),new=len(n),receipts=pin(table))
    print("PILOTHOUSE",i,len(order),"new cards",sha(dest),flush=True)
    return identity,table,timing,(sig,points,n)


if __name__=="__main__":
    setup()
    for k in sys.argv[2:]:
        h=Path(sys.argv[1])
        assert ready(h,int(k))
        mask(h,int(k),True)
