"""STAGECRAFT. Check fixed small author training and read out mechanical scores."""
from collections import defaultdict
import sys
import math
from pathlib import Path
from statistics import median
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import seafold_verify as check
from seafold_verify import policy as r,grade,c,w
from tokenizers import Tokenizer
import stagecraft_fit as b

PAIRS={"same_job":((0,3),(1,2)),"swap_device":((0,1),(2,3)),"swap_owner":((0,2),(1,3))}
SCORES=("success","strict","short_all","complete","instant","delayed","role","tool","signal","detail",
        "answer_job","answer_tool","answer_effect","concurrent","coherent")
STORIES=("story","job","tool","effect","instant","delayed","interruption","reset")


def grade_one(reference,tokenizer,mask,index,record):
    form,d,g=index
    old=form=="retained"
    names=tuple("0123") if old else STORIES
    assert set(record)==set(names) if old else set(record)==set(names)|{"account"}
    if not old:check.word(record["account"])
    data={k:list(check.decode(record[k],tokenizer,mask,192 if k=="story" else 12))for k in names}
    for l in range(r.N):
        j=g*r.N+l
        if old:
            yield from grade.practice_checks([data[name][l] for name in names],j)
            continue
        row=grade.mark(reference,form,j,d,{k:v[l]for k,v in data.items()})
        text=data["story"][l]["text"]
        words=set(c.words(text))
        jobs,material,devices,effects=tuple(sum(v[k]in words for v in pool)for pool,k in
                                            ((c.JOBS,0),(c.JOBS,1),(c.DEVICES,0),(c.DEVICES,1)))
        strict=int(row["success"]and max(jobs,material,devices,effects)==1)
        yield dict(**row,jobs=jobs,materials=material,devices=devices,effects=effects,
                   strict=strict,concurrent=row["success"]*row["short_all"],
                   coherent=strict*row["short_all"]*row["delayed"],
                   attempts=sum(data[k][l]["blocked"] for k in names),
                   raw_answer=w.stamp([data[k][l]["ids"]for k in names]),story_hash=w.stamp(data["story"][l]["ids"]))


def measure(dest,key,corpus,tok,mask,records):
    rows=[]
    keep=[]
    for index in r.EXAM:
        target=keep if index[0]=="retained"else rows
        target.extend(grade_one(corpus,tok,mask,index,records[index]))
    by={(z["form"],z["j"],z["change"]):z for z in rows}
    for label,content in (("items",rows),("old",keep),("panels",grade.summary(rows,keep))):
        dest[label].extend(dict(**key,**z)for z in content)
    for form in c.FORMS:
        for change,edges in PAIRS.items():
            batch=[(by[form,j,l],by[form,j,b])for j in range(c.N)for l,b in edges]
            tests={k:sum(a[k]*b[k]for a,b in batch)for k in SCORES}
            count=sum(a["story_hash"]==b["story_hash"]for a,b in batch)
            dest["pairs"].append(dict(**key,form=form,change=change,n=len(batch),same=count,**tests))
    for z in dest["panels"][-2:]:
        print(*key.values(),*[z[k]for k in ("form","structure","role","tool","detail","signal","success",
           "strict","short_all","instant","delayed","complete","same_sentences","lines")],flush=True)


def write_all(study,dest):
    for name,rows in dest.items():
        for j in range(0,len(rows),1600):
            fn="%s_%s_%02d.csv"%(study,name,1+j//1600)
            report.output(fn,rows[j:j+1600])
            assert (report.HERE/"metrics"/fn).stat().st_size<940000


def emit():
    h=report.DATA.resolve()
    get=lambda p:report.read(p.relative_to(h))
    dest=defaultdict(list)
    symbol=h/"v2books/edition1/alphabet.json"
    assert w.digest(symbol)==w.ALPHABET
    tok=Tokenizer.from_file(str(symbol))
    for i in (1,2,3):
        ref=grade.corpus(i)
        panel=b.pack.prompts(h,i)
        meta=None
        for a in b.ACTORS:
            p=b.folder(h,a,i)
            if not (p/"settings.json").exists():continue
            key=dict(author=a,seed=i)
            if meta is None:meta=b.parent.course.generate(h,i)[-1]
            cfg=get(p/"settings.json")
            assert cfg["actor"]==a and cfg["seed"]==i and cfg["code"]==b.files()
            assert meta==cfg["targets"]and cfg["planned"]==w.PLAN and cfg["probes"]==w.PROBES
            dest["setups"].append(dict(**key,setup=w.digest(p/"settings.json"),base=cfg["parent"]["sha256"],
               origin=cfg["original"],constant=cfg["constant"],alphabet=w.ALPHABET,code=w.stamp(cfg["code"]),
               course=meta["corpus"],prompts=w.stamp(panel),total=cfg["total"],changed=cfg["changed"],
               framework=cfg["framework"],batch=cfg["batch"],ticks=cfg["ticks"],rate=cfg["rate"],split=cfg["split"]))
            base=None
            for phase,first,last in (("pre",1,70),("fit",61,360)):
                source=p/(phase+".json")
                if not source.exists():break
                x=get(source)
                assert x["method"]==cfg and x["first"]==first and x["last"]==last
                assert x["source"]==w.digest(p/("pre.json" if first==61 else "settings.json"))
                assert x["checkpoint"]==w.digest(p/"saved.pt")
                assert first==1 or w.digest(p/"final.f32")==x["trained"]
                assert x["trained"]!=cfg["layer"]and x["all"]!=cfg["original"]
                assert x["wall"]>=sum(x["seconds"])>0
                if first==1:base=x
                else:
                    assert (base["anchor"],base["witness"])==(x["anchor"],x["witness"])
                    assert base["updates"][-10:]==x["updates"][:10]
                dest["receipts"].append(dict(**key,stage=phase,setup=w.digest(p/"settings.json"),record=w.digest(source),
                    first=first,last=last,ready=x["ready"],wall=x["wall"],median=median(x["seconds"]),
                    anchor=x["anchor"],witness=x["witness"],saved=x["checkpoint"],final=x["all"],layer=x["trained"]))
                for t,entry,seconds in zip(range(first,last+1),x["updates"],x["seconds"],strict=True):
                    assert entry["step"]==t and math.isfinite(entry["loss"])and math.isfinite(entry["norm"])
                    assert 0<=entry["exact"]<=16 and seconds>0
                    dest["steps"].append(dict(**key,stage=phase,seconds=seconds,**entry))
            if not(p/"exam.json").exists():continue
            proof=get(p/"exam.json")
            v=proof["proof"]
            assert v["fit"]==w.digest(p/"fit.json")and v["trained"]==x["all"]and v["queries"]==w.stamp(panel)
            assert v["reader"]==w.digest(b.HERE/"stagecraft_read.py")
            replay=p/"replay.json"
            record=None
            if replay.exists():
                record=get(replay)
                assert v==record["proof"]
            dest["read"].append(dict(**key,model=x["all"],reader=v["reader"],clock=v["clock"],steps=v["steps"],
                fields=v["fields"],wall=proof["wall"],start=proof["ready"],evidence=w.digest(p/"exam.json"),
                replay=w.digest(replay)if record else "",again=record["wall"]if record else 0))
            assert set(v["results"])==set(map(r.part,r.EXAM))
            records={}
            for index in r.EXAM:
                path=p/r.part(index)
                assert v["results"][path.name]==w.digest(path)
                records[index]=get(path)
            measure(dest,key,ref,tok,panel["legal"],records)
    write_all("stagecraft",dest)


if __name__=="__main__":emit()
