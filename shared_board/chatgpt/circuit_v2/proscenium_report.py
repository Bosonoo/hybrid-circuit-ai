"""PROSCENIUM. Reduce uninterrupted responses to scores and fingerprints, including failures."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from proscenium_mask import mask,ready,cases,pin,setup,COURSES,ARMS,BITS,rows
from proscenium_marks import RATINGS
from pilothouse_report import ask,utterance
from report import output
import proscenium_counts as public


def export(h,i):
    header,runs,receipts,(old,labels,ranks)=mask(h,i)
    if header["new"]:
        proof,answers=RATINGS[i]
        assert proof==header["cards"]
        values=answers.split()
        assert len(values)==header["new"]and all(len(s)==5 and set(s)<={"0","1"}for s in values)
    else:values=[]
    records=[];lines=[]
    for c in COURSES:
        for a in ARMS:
            for n,(x,u)in enumerate(zip(cases.deck(i),receipts[c,a],strict=True)):
                v=u["output"]
                text=labels[c,a,n];order=ranks.get(text,0)
                bits="00000"if text=="none"else(values[order-1]if order else old[text])
                tag=dict(seed=i,course=c,arm=a,n=n,scene=x["scene"],j=x["j"])
                group=[]
                for k,((kind,line),e)in enumerate(zip(x["turns"],v["history"],strict=True)):
                    ref=x["endpoint"]if kind=="route"else x["location"]if kind=="place"else ""
                    strict,loose=ask(ref,e)
                    detail=utterance(e)
                    assert detail["request"]==pin(line)
                    w=v["checks"][0]if kind=="route"else {}
                    if w:assert 2<=w["size"]==len(w["gap"])<=6
                    gaps=w.get("gap",[])
                    exact=int(bool(gaps)and min(gaps)>1.e-6)
                    row=dict(**tag,k=k,role=kind,**detail,target=pin(ref),exact=strict,short=loose,
                          panel=x["panel"],distance=x["depth"],before_story=x["first"],flip=x["invert"],
                          internal=exact,width=len(gaps),margins=pin(gaps),gap=round(1.e6*min(gaps))if gaps else 0)
                    group.append(row)
                lines.extend(group)
                records.append(dict(**tag,study=pin(x),digest=u["digest"],exam_ms=u["exam"],repeat_ms=u["repeat"],
                    state=v["snapshot"],logs=pin(group),signature=text,rank=order,**dict(zip(BITS,map(int,bits),strict=True))))
    header.update(ratings=pin(values),receipts=pin(records),rows=pin(lines))
    return dict(models=[header],runs=runs,records=records,lines=lines)


def report(h):
    table={k:[]for k in public.RAW}
    for i in (1,2,3):
        if not ready(h,i):continue
        for k,v in export(h,i).items():table[k].extend(v)
    assert table["models"]
    table.update(public.total(**table))
    for k,data in table.items():
        for j in range(0,len(data),768):
            output(f"proscenium_{k}_{j//768+1:03d}.csv",data[j:j+768])
        assert list(rows(k,"proscenium"))==data,k
    public.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
