"""CROSSWALK. Distinct story cards only. Include every visit even if selection failed."""
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crosswalk_run as exam
from crosswalk_run import folder,pin,rows,sha,setup,deck,ARMS
from gangway_mask import card,previous,BITS


def known(i):
    refs=previous(i)
    for q in rows("visits","promptline"):
        if q["seed"]!=i or q["signature"]=="none":continue
        grade="".join(str(q[k])for k in BITS)
        assert refs.setdefault(q["signature"],grade)==grade
    return refs


def collect(h,i,write=False):
    d=folder(h,i)
    cfg,ref=exam.reference(h,i)
    prior=known(i)
    records={}
    labels={}
    fresh={}
    for a in ARMS:
        exam.sealed(d,cfg,ref,a,0,"check")
        for n,x in enumerate(deck(i)):
            first,rev=[exam.sealed(d,cfg,ref,a,n,p)for p in ("exam","repeat")]
            assert first["proof"]==rev["proof"]
            u=first["proof"]["data"]
            if a in exam.COUPLED:
                twin="reader" if a=="both"else "joint"
                exam.compare(records[twin,n][0],u)
            records[a,n]=(u,first["digest"],rev["digest"],round(first["seconds"]*1000),round(rev["seconds"]*1000))
            reply,=[q["reply"]["text"]for (r,_),q in zip(x["turns"],u["history"],strict=True)if r=="story"]
            key="none"
            if reply:
                item=card("pagedirect"+str(x["j"]//12),x["j"],reply)
                key=pin(item)
                if key not in prior:assert fresh.setdefault(key,item)==item
            labels[a,n]=key
    order=sorted(fresh,key=lambda k:pin(("crosswalk",k,i)))
    ranks={key:j for j,key in enumerate(order,1)}
    raw="".join(json.dumps(dict(id=ranks[key],**fresh[key]),ensure_ascii=False)+"\n" for key in order).encode("utf8")
    dest=d/"cards.jsonl"
    assert dest.resolve()==dest
    if write and not dest.exists():
        with dest.open("xb")as file:file.write(raw)
    assert dest.read_bytes()==raw
    digest=sha(dest)
    print("CROSSWALK cards",i,len(order),digest,flush=True)
    return cfg,records,labels,prior,ranks,digest


if __name__=="__main__":
    setup()
    collect(Path(sys.argv[1]),int(sys.argv[2]),True)
