"""PORTICO. Verify both control runs before comparing any new command choices."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import chorus_report as voice
import prompter_report as base
import portico_confirm as examiner
import portico_run as run
import portico_counts as counts
from portico_counts import ALL,TRAIN,MODES,rows,route_id,pin
from portico_fit import place,base as original,source,read,setup,data,ROOT
from report import output


def dialog(h,i):
    d=place(h,i)
    _,marks=examiner.readers(h,i)
    assert run.PATHS==ALL[:4]and run.ARMS==TRAIN and run.MODES==MODES
    one,two,three,four=[read(d/(p+".json"))for p in examiner.PHASES]
    for flag,e,r in ((False,one,two),(True,three,four)):
        ref=examiner.earlier(h,i,flag)
        assert e["proof"]==r["proof"] and e["proof"]["cfg"]==examiner.cfg(i,marks,ref)
        assert e["stamp"]==r["stamp"]==pin(r["proof"])
        examiner.parity(e["proof"]["tests"],ref)
    q=one["proof"]["tests"]
    fresh=three["proof"]["tests"]
    assert len(q)==171 and len(fresh)==24
    quotes=[];extra=[]
    with patch.object(voice,"ARMS",ALL):
        for u in q:quotes.extend(voice.flatten(i,u["panel"],u["index"],u))
        for j,v in enumerate(fresh):
            assert v["index"]==j and v["panel"]=="third"
            extra.extend(voice.flatten(i,"third",j,v))
    meta=dict(seed=i,config=pin(one["proof"]["cfg"]),other=pin(three["proof"]["cfg"]),test=data.TEST,
             exam=one["stamp"],exam_ms=one["ms"],repeat_ms=two["ms"],quotes=pin(quotes),
             final=three["stamp"],third_ms=three["ms"],reverse_ms=four["ms"],extra=pin(extra),
             pieces=sum(r["pieces"]for r in fresh),padded=sum(r["padded"]for r in fresh),models=pin(marks))
    return dict(readers=[meta],quotes=quotes,extra=extra),marks


def collect(h,i):
    d=place(h,i)
    with patch.multiple(base,train=run.train,place=place,ARMS=TRAIN,MODES=MODES,code=run.code):
        out=base.export(h,i)
    proof=read(d/"exam.json")["proof"]
    parent=source.load(h,i,"indirect")[1]
    assert read(d/"material.json")==read(original.place(h,i)/"material.json")
    assert proof["cfg"]["origin"]==pin(read(d/"material.json"))
    rec=run.Recorded(h,i)
    for phase in ("exam","repeat"):
        assert read(d/("exposures_"+phase+".json"))==dict(source=rec.receipt,receipt=pin(proof),n=len(rec.files))
    ref,=[r for r in rows("fits","subtext")if r["seed"]==i and r["arm"]=="indirect"]
    assert ref["file"]==parent["mark"]["file"]
    for r in out["fits"]:
        z=read(place(h,i,r["arm"])/"fit.json")
        c=z["cfg"]
        assert c==dict(parent["cfg"],arm=r["arm"],code=run.train.code())
        r.update(mid1=z["early"]["file"],mid2=z["mid"]["file"],local=parent["mark"]["file"],
                 paths=c["paths"],reviews=c["voices"],test_inputs=rec.receipt,previous_words=ref["previous_words"],
                 **{k:c[k]for k in ("commands","subtext","parent_words","revised_words","revised_pieces")})
    out["runs"][0]["fits"]=pin(out["fits"])
    joint,marks=dialog(h,i)
    assert all(proof["cfg"]["model"][route_id(k)]==marks[k]for k in run.PATHS)
    out.update(joint)
    return out


def main(h):
    setup()
    data0={k:[]for k in counts.RAW}
    for i in (1,2,3):
        if not (h/ROOT/str(i)/"repeat.json").exists():continue
        for k,v in collect(h,i).items():data0[k].extend(v)
    assert data0["runs"]
    data0.update(counts.total(data0))
    for k,v in data0.items():
        n=171 if k=="quotes"else 1024
        for j in range(0,len(v),n):output(f"portico_{k}_{1+j//n:03d}.csv",v[j:j+n])
        assert v==list(rows(k,"portico")),k
    counts.verify()


if __name__=="__main__":main(Path(sys.argv[1]))
