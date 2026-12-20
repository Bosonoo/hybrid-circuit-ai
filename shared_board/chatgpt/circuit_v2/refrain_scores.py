"""Recount first replies and both independent questions from private contacts."""
import json
from hashlib import sha256
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from refrain_cases import grade,cases,CASES,LIMIT,TEMP,mark
from refrain_run import PARENTS,TREATMENTS,noise,source,digest
from ribbon_port import SheetAlphabet


def recount(sub,probe,mode,cfg,codec,port):
    folder=report.DATA/sub
    base=probe+"_"+mode
    doc=report.read(sub/(base+".json"))
    assert doc["mode"]==mode and doc["probe"]==probe and doc["tag"]==cfg["model"]
    assert doc["config"]==digest(folder/"settings.json")
    assert doc["drift"]==0. and doc["restart"]==(mode in ("long","short"))
    content=(folder/(base+".private")).read_bytes()
    assert sha256(content).hexdigest()==doc["sha256"]
    records=json.loads(content)
    rows=[]
    for i,(example,sample,record) in enumerate(zip(cases(),records,doc["rows"],strict=True)):
        def decode(x,cap):
            idx=x["ids"]
            assert len(idx)<=cap and all(j>=8 and port.mask[j] for j in idx)
            assert x["reason"]==("limit" if len(idx)==cap else "end")
            assert 0<=x["blocked"]<=min(cap,len(idx)+1)
            text=codec.decode([j-8 for j in idx])
            assert text==x["text"]
            return text,x["reason"]
        stories=mode in ("long","short")
        text,how=decode(sample["output"],LIMIT if stories else 32)
        extra=[]
        if stories:
            extra.extend(decode(sample["item"],16))
            extra.extend(decode(sample["name"],16))
        r=grade(example,mode,text,how,*extra)
        expected=dict(index=i,mode=mode,pair=i//2,side=i%2,probe=probe,contacts=len(sample["output"]["ids"]),
                      blocked_argmax=sample["output"]["blocked"],end=how,length=len(text),
                      text_hash=sha256(text.encode()).hexdigest(),**r)
        assert record==expected
        rows.append(record)
    def twins(key):
        return sum(a[key]*b[key] for a,b in zip(rows[::2],rows[1::2],strict=True))
    counts={k:sum(d[k] for d in rows) for k in
            ("stopped","reached","early","late","object_right","name_right","ok","complete","blocked_argmax")}
    counts.update(rows=len(rows),pairs=twins("complete"),draft_pairs=twins("ok"),
                  alt_replies=sum(d["alternative"]>0 for d in rows),
                  max_words=max(d["nwords"] for d in rows),words=sum(d["nwords"] for d in rows),
                  seconds=doc["seconds"],receipt=doc["sha256"],weights=cfg["sha256"])
    return rows,counts


def emit():
    from tokenizers import Tokenizer
    vocab=report.DATA/"v2books"/"edition1"/"alphabet.json"
    if not vocab.exists():
        return
    code=digest(vocab)
    codec=Tokenizer.from_file(str(vocab))
    port=SheetAlphabet(vocab)
    from refrain_fits import emit as fits
    history=fits(codec)
    rows=[]
    table=[]
    for seed in range(1,4):
        draw=sha256(noise(seed).numpy().tobytes()).hexdigest()
        for a in PARENTS:
            for trial in TREATMENTS:
                tag=a+str(seed)
                sub=Path("v2refrain"+trial+tag)
                folder=report.DATA/sub
                if not (folder/"settings.json").exists():
                    continue
                cfg=report.read(sub/"settings.json")
                assert cfg["trial"]==trial and cfg["seed"]==seed
                assert cfg["mark"]==mark() and cfg["draws"]==draw
                assert cfg["temp"]==TEMP and cfg["limit"]==LIMIT and cfg["alphabet"]==code
                for k,v in cfg["code"].items():
                    assert source(k)==v
                if trial=="before":
                    p,=report.DATA.glob("v2workspace*/"+tag+".f32")
                    stats=report.read(p.with_suffix(".json").relative_to(report.DATA))
                    assert stats["progress"][-1]["sha256"]==cfg["sha256"]
                for probe in ("ordinary","silent","exchange"):
                    for mode in CASES:
                        f=folder/(probe+"_"+mode+".json")
                        if not f.exists():
                            continue
                        items,totals=recount(sub,probe,mode,cfg,codec,port)
                        meta=dict(model=tag,seed=seed,trial=trial)
                        rows.extend(dict(**meta,**r) for r in items)
                        table.append(dict(**meta,probe=probe,mode=mode,**totals))
    if table:
        for i in range(1,4):
            part=[d for d in rows if d["seed"]==i]
            if part:
                report.output("refrain_replies"+str(i)+".csv",part)
        report.output("refrain_panels.csv",table)
        index={(r["model"],r["trial"],r["mode"]):r for r in table if r["probe"]=="ordinary"}
        gates=[]
        for tag,trial in sorted({(k,m) for k,m,_ in index}):
            if not all((tag,trial,c) in index for c in CASES):
                continue
            long,short,wait,number=[index[tag,trial,c] for c in CASES]
            content=long["pairs"]>=4 and short["pairs"]>=4 and min(wait["ok"],number["ok"])>=11
            old=history.get((tag,trial))
            if old:
                assert old["weights"]==long["weights"]
            gates.append(dict(model=tag,seed=int(tag[-1]),trial=trial,long=long["pairs"],short=short["pairs"],
                              wait=wait["ok"],arithmetic=number["ok"],content=content,
                              retained=old["retained"] if old else None,partial=bool(long["pairs"]),
                              passed=bool(content and old["retained"]) if old else None))
        if gates:
            report.output("refrain_gates.csv",gates)
    print("REFRAIN",len(table),"panels",len(rows),"replies",flush=True)


if __name__=="__main__":
    emit()
