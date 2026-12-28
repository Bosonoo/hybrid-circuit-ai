"""Reuse identical PROSCENIUM story cards. Send only new blinded cards to the local assessment."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from gangway_run import folder,validated,sha,setup,pin,cases,ROOT
from proscenium_mask import earlier,BITS,card,rows


def previous(i):
    found=earlier(i)
    rec=[r for r in rows("records","proscenium")if r["seed"]==i]
    assert len(rec)==384
    for r in rec:
        key=r["signature"]
        if key=="none":continue
        a="".join(str(r[b])for b in BITS)
        assert found.setdefault(key,a)==a
    return found


def gather(h,i,make=False):
    d=folder(h,i)
    cfg,parts=validated(h,i)
    known=previous(i)
    chosen=[]
    fresh={}
    for n,(a,b)in zip(cases.optical(),parts,strict=True):
        words=a["proof"]["history"]
        scene=cases.deck(i)[n]
        text,=[r["reply"]["text"]for r,(name,line)in zip(words,scene["turns"],strict=True)if name=="story"]
        k="none"
        if text:
            entry=card("pagedirect"+str(scene["j"]//12),scene["j"],text)
            k=pin(entry)
            if k not in known:assert fresh.setdefault(k,entry)==entry
        chosen.append(k)
    listing=sorted(fresh,key=lambda k:pin((i,"gangway",k)))
    ranks={v:r for r,v in enumerate(listing,1)}
    content="".join(json.dumps(dict(id=ranks[k],**fresh[k]),ensure_ascii=False)+"\n"for k in listing).encode("utf8")
    dest=d/"cards.jsonl"
    assert dest==dest.resolve()
    if make and not dest.exists():
        with dest.open("xb")as f:f.write(content)
    assert dest.read_bytes()==content
    digest=sha(dest)
    print("GANGWAY",i,len(listing),digest,flush=True)
    return cfg,parts,known,chosen,ranks,digest


if __name__=="__main__":
    setup()
    for k in sys.argv[2:]:gather(Path(sys.argv[1]),int(k),True)
