"""SUBTEXT. Compare only completed and exactly replayed fits and test passes."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import chorus_report as voice
import prompter_report as base
import subtext_confirm as examiner
import subtext_run as run
import subtext_counts as counts
from subtext_counts import ALL,TRAIN,MODES,rows,route_id,pin
from subtext_fit import place,base as original,data,read,setup
from report import output


def dialog(h,i):
    d=place(h,i)
    ref=examiner.earlier(h,i)
    _,marks=examiner.readers(h,i)
    info=examiner.cfg(i,marks,ref)
    assert run.ALL==ALL and run.ARMS==TRAIN and run.MODES==MODES
    one,two,three,four=[read(d/(p+".json"))for p in examiner.PHASES]
    for e,r in ((one,two),(three,four)):
        assert e["proof"]==r["proof"] and e["proof"]["cfg"]==info
        assert e["stamp"]==r["stamp"]==pin(r["proof"])
    q=one["proof"]["tests"]
    fresh=three["proof"]["tests"]
    assert len(q)==171 and len(fresh)==24
    quotes=[];extra=[]
    with patch.object(voice,"ARMS",ALL):
        for u,v in zip(q,ref["tests"],strict=True):
            assert all(u[k]==v[k]for k in ("panel","index","text","signals"))
            assert u["y"]["equal"]==v["y"]["equal"]
            quotes.extend(voice.flatten(i,u["panel"],u["index"],u))
        for j,v in enumerate(fresh):
            assert v["text"]==pin(examiner.fresh.held(*examiner.fresh.KEYS[j]))
            assert v["index"]==j and v["panel"]=="third"
            extra.extend(voice.flatten(i,"third",j,v))
    meta=dict(seed=i,config=pin(info),original=pin(ref),test=data.TEST,
             exam=one["stamp"],exam_ms=one["ms"],repeat_ms=two["ms"],quotes=pin(quotes),
             final=three["stamp"],third_ms=three["ms"],reverse_ms=four["ms"],extra=pin(extra),
             pieces=sum(r["pieces"]for r in fresh),padded=sum(r["padded"]for r in fresh),models=pin(marks))
    return dict(readers=[meta],quotes=quotes,extra=extra),marks


def collect(h,i):
    d=place(h,i)
    with patch.multiple(base,train=run.train,place=place,ARMS=TRAIN,MODES=MODES,code=run.code):
        out=base.export(h,i)
    proof=read(d/"exam.json")["proof"]
    parent=original.load(h,i,"equal")[1]
    assert read(d/"material.json")==read(original.place(h,i)/"material.json")
    assert proof["cfg"]["origin"]==pin(read(d/"material.json"))
    rec=run.Recorded(h,i)
    for phase in ("exam","repeat"):
        assert read(d/("exposures_"+phase+".json"))==dict(source=rec.receipt,receipt=pin(proof),n=len(rec.files))
    # Reconstruct how many older words the new words displace directly from text.
    previous=0
    for k in range(128):
        w,m=examiner.fresh.select(k)
        old=examiner.fresh.prior.prior.material(i,k,w,m,"together")
        previous+=sum(len(examiner.fresh.words(old[j][0]))for j in examiner.fresh.QUOTED)
    for r in out["fits"]:
        z=read(place(h,i,r["arm"])/"fit.json")
        c=z["cfg"]
        for k in ("paths","voices","material","order","initial","baseline"):
            assert c[k]==parent["cfg"][k]
        _,doc=data.training(h,i,r["arm"])
        assert c["subtext"]==pin(doc)
        parts=doc["parts"][r["arm"]]
        assert c["revised_pieces"]==sum(p["pieces"]for p in parts)
        r.update(mid1=z["early"]["file"],mid2=z["mid"]["file"],ordinary=parent["mark"]["file"],
                 paths=c["paths"],reviews=c["voices"],test_inputs=rec.receipt,previous_words=previous,
                 cache_ms=sum(p["ms"]for p in parts),padded=sum(p["padded"]for p in parts),
                 **{k:c[k]for k in ("commands","subtext","parent_words","revised_words","revised_pieces")})
    out["runs"][0]["fits"]=pin(out["fits"])
    joint,marks=dialog(h,i)
    assert all(proof["cfg"]["model"][route_id(k)]==v for k,v in marks.items())
    out.update(joint)
    return out


def main(h):
    setup()
    data0={k:[]for k in counts.RAW}
    for i in (1,2,3):
        if not (h/"v2subtext29"/str(i)/"commands"/"repeat.json").exists():continue
        for k,v in collect(h,i).items():data0[k].extend(v)
    assert data0["runs"]
    data0.update(counts.total(data0))
    for k,v in data0.items():
        n=171 if k=="quotes"else 1024
        for j in range(0,len(v),n):output(f"subtext_{k}_{1+j//n:03d}.csv",v[j:j+n])
        assert v==list(rows(k,"subtext")),k
    counts.verify()


if __name__=="__main__":main(Path(sys.argv[1]))
