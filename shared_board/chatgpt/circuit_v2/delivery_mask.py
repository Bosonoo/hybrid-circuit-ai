"""TALKBACK delivery. Blind only the stories never read in the identical situation."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from delivery_run import PANELS,ROOT,folder,read,sha,pin,rows,cases,header,setup
import bandstand_mask as earlier
from bandstand_mask import BITS,evidence,card,play


def ready(h,i):
    return all((h/ROOT/str(i)/f"{p}_{r}{j}.json").is_file()
       for p in PANELS for r in ("exam","repeat")for j in range(12))


def digest(h,i):
    d=folder(h,i)
    rec=read(d/"sealed.json");base=rec["header"]
    assert base==header(h,i)and sha(d/"desk.pt")==rec["sha"]
    check=read(d/"check.json")
    assert check["package"]==rec["sha"]and check["source"]==pin(base)and check["seed"]==i
    old,=[v for v in rows("models","bandstand")if v["seed"]==i]
    assert old["atlas"]==check["reference"]and old["pack"]==base["old"]and old["model"]==base["writer"]
    return d,check,dict(seed=i,pack=rec["sha"],n=base["n"],parent=base["old"],writer=base["writer"],
             decision=base["decision"],first=base["first"],leakage=check["leakage"],receipt=pin(base))


def mask(h,i,write=False):
    current=digest(h,i)
    baseline=earlier.digest(h,i)
    table={(r["panel"],r["j"]):r for r in rows("ratings","bandstand")if r["seed"]==i}
    controls={};known={};fresh={};track={}
    for p in PANELS:
        for j,t in enumerate(cases(i,p)):
            old,_=evidence(baseline,p,j,t)
            now,_=evidence(current,p,j,t)
            checks=controls[p,j]=dict(baseline=pin(old),tested=pin(now))
            if p.startswith("pagecancel"):continue
            standard=table[p,j]
            for text,tag,code in ((old["turns"][1]["send"],"","signature"),
                                  (old["control"][1]["text"],"direct_","alternate")):
                bits="".join(str(standard[tag+k])for k in BITS)
                sig=pin(card(p,t["index"],text))if text else "none"
                assert sig==standard[code]
                if sig!="none":assert known.setdefault(sig,bits)==bits
                if not tag:track[p,j]=(sig,int(bits=="11111"),bits)
            for text in (now["turns"][1]["send"],now["control"][1]["text"]):
                if not text:continue
                item=card(p,t["index"],text)
                if pin(item)==track[p,j][0]:continue
                # The prior independent output can differ from the submission.
                key=pin((t["turns"][1][1],item))
                assert fresh.setdefault(key,item)==item
    order=sorted(fresh,key=lambda k:pin(("delivery",i,k)))
    ids={k:j for j,k in enumerate(order,1)}
    data="".join(json.dumps(dict(id=ids[k],**fresh[k]),ensure_ascii=False)+"\n"for k in order).encode()
    d,_,entry=current
    dest=d/"cards.jsonl"
    assert dest==dest.resolve()
    if write and not dest.exists():
        with dest.open("xb")as f:f.write(data)
    assert dest.read_bytes()==data
    entry.update(new=len(ids),cards=sha(dest),
         contrast=pin([controls[p,j]for p in PANELS for j in range(12)]))
    print("TALKBACK delivery",i,len(ids),"cards",entry["cards"],flush=True)
    return current,(known,ids,track)


if __name__=="__main__":
    setup()
    for i in sys.argv[2:]:
        assert ready(Path(sys.argv[1]),int(i))
        mask(Path(sys.argv[1]),int(i),True)
