"""PITLIGHT. Reconcile the frozen interventions and the later route and command replays."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import chorus_report as voice
import prompter_report as base
import pitlight_confirm as examiner
import pitlight_run as run
import pitlight_counts as counts
from pitlight_counts import ALL,TRAIN,MODES,rows,route_id,pin
from pitlight_fit import place,original,read,setup,check,ROOT
from report import output


def dialog(h,i):
    d=place(h,i)
    root,reference=examiner.prior.reference(h,i)
    original_exam=read(original.place(h,i)/"confirm.json")
    assert original_exam["proof"]==read(original.place(h,i)/"reverse.json")["proof"]
    assert original_exam["digest"]==pin(original_exam["proof"])
    columns={}
    assert ALL==run.ALL and TRAIN==run.train.ARMS and MODES==run.MODES
    frozen=examiner.frozen(h,i)
    x,y=[read(d/(name+".json")) for name in ("confirm","reverse")]
    proof=x["proof"]
    assert proof==y["proof"]and pin(proof)==x["stamp"]==y["stamp"]
    for labels,data in ((examiner.FROZEN,frozen),(ALL,proof)):
        _,marks=examiner.readers(h,i,labels)
        assert data["cfg"]==examiner.cfg(i,h,reference,marks)
        assert list((v["panel"],v["index"]) for v in data["tests"])==[
                 (p,j)for p in examiner.PANELS for j in range(len(examiner.KEYS[p]))]
        columns.update(marks)
    quotes=[]
    for r,t,u in zip(proof["tests"],frozen["tests"],original_exam["proof"]["tests"],strict=True):
        p,j=r["panel"],r["index"]
        assert (p,j)==(u["panel"],u["index"])
        _,ref=examiner.prior.observe(root,reference,p,j)
        for col in ("text","signals"):
            assert r[col]==t[col]==u[col]==ref[col]
        assert r["y"]["equal"]==u["y"]["equal"]
        assert all(r["y"][a]==w for a,w in t["y"].items())
        examiner.no_open(r["y"])
        with patch.object(voice,"ARMS",ALL):quotes.extend(voice.flatten(i,p,j,r))
    rec=original.load(h,i,"equal")[1]
    calibrated=check(h,i,rec)
    meta=dict(seed=i,config=pin(proof["cfg"]),original=original_exam["digest"],
         frozen=pin(frozen),bias=round(1.e9*calibrated["bias"]),sample=calibrated["n"],
         before_ms=read(d/"frozen.json")["ms"],restore_ms=read(d/"again.json")["ms"],
         exam=x["stamp"],exam_ms=x["ms"],repeat_ms=y["ms"],quotes=pin(quotes),models=pin(columns))
    return dict(readers=[meta],quotes=quotes),columns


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
    for r in out["fits"]:
        z=read(place(h,i,r["arm"])/"fit.json")
        for k in ("paths","voices","material","order","pieces","initial","baseline"):
            assert z["cfg"][k]==parent["cfg"][k]
        r.update(mid1=z["early"]["file"],mid2=z["mid"]["file"],ordinary=parent["mark"]["file"],
                 paths=z["cfg"]["paths"],reviews=z["cfg"]["voices"],test_inputs=rec.receipt)
    out["runs"][0]["fits"]=pin(out["fits"])
    joint,marks=dialog(h,i)
    assert all(proof["cfg"]["model"][route_id(k)]==v for k,v in marks.items())
    out.update(joint)
    return out


def main(h):
    setup()
    data={k:[]for k in counts.RAW}
    for i in (1,2,3):
        if not (h/ROOT/str(i)/"repeat.json").exists():continue
        for k,v in collect(h,i).items():data[k].extend(v)
    assert data["runs"]
    data.update(counts.total(data))
    for k,v in data.items():
        n=171 if k=="quotes"else 1024
        for j in range(0,len(v),n):output(f"pitlight_{k}_{1+j//n:03d}.csv",v[j:j+n])
        assert v==list(rows(k,"pitlight")),k
    counts.verify()


if __name__=="__main__":main(Path(sys.argv[1]))
