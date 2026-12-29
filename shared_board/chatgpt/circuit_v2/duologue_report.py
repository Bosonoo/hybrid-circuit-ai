"""DUOLOGUE. Publish only hashes, counts, margins and costs, never private traces."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import prompter_report as base
import chorus_report as voices
import duologue_confirm as judge
import duologue_counts as scores
from duologue_run import train,place,code,ARMS,MODES,pin
from duologue_fit import read,sha
from duologue_counts import rows,TEST
from report import output


def collect(h,i):
    d=place(h,i)
    with patch.multiple(base,train=train,place=place,ARMS=ARMS,MODES=MODES,code=code):
        out=base.export(h,i)
    stamp=read(d/"material.json")
    proof=read(d/"exam.json")["proof"]
    assert stamp==read(train.x.place(h,i)/"material.json")and stamp["cfg"]==train.x.origin(h,i)
    assert pin(stamp)==proof["cfg"]["origin"]
    parent=train.load(h,i,"control")[1]
    assert proof["cfg"]["model"]["control"]==parent["rows"][-1]["writer"]
    for r in out["fits"]:
        z=read(place(h,i,r["arm"])/"fit.json")
        assert z["cfg"]["baseline"]==parent["mark"]["file"]
        r.update(mid1=z["early"]["file"],mid2=z["mid"]["file"],control=z["cfg"]["baseline"],
                 earlier=z["cfg"]["earlier"],sensor=pin(stamp),paths=z["cfg"]["paths"],
                 base_words=z["cfg"]["base_words"],reviews=z["cfg"]["voices"],rival=z["cfg"]["reference"])
    out["runs"][0]["fits"]=pin(out["fits"])
    live,reference=judge.reference(h,i)
    _,marks=judge.readers(h,i)
    x,y=[read(d/(k+".json"))for k in ("confirm","reverse")]
    assert pin(x["proof"])==x["digest"]==y["digest"]and x["proof"]==y["proof"]
    assert x["proof"]["cfg"]==judge.cfg(i,reference,marks)
    assert all(proof["cfg"]["model"][k]==r for k,r in marks.items())
    values=x["proof"]["tests"]
    assert [(u["panel"],u["index"])for u in values]==[(p,j)for p in judge.PANELS for j in range(len(judge.KEYS[p]))]
    quotes=[]
    with patch.object(voices,"ARMS",TEST):
        for v in values:
            p,j=v["panel"],v["index"]
            _,source=judge.observe(live,reference,p,j)
            assert (v["text"],v["signals"],v["features"])==(source["text"],source["signals"],source["archive"])
            quotes.extend(voices.flatten(i,p,j,v))
    out["quotes"]=quotes
    out["readers"]=[dict(seed=i,config=pin(x["proof"]["cfg"]),voices=reference["hash"],
        exam=x["digest"],exam_ms=x["ms"],repeat_ms=y["ms"],quotes=pin(quotes),models=pin(marks))]
    return out


def emit(h):
    train.setup()
    tables={k:[]for k in scores.RAW}
    for i in (1,2,3):
        if not (h/train.ROOT/str(i)/"reverse.json").is_file():continue
        for k,v in collect(h,i).items():tables[k].extend(v)
    tables.update(scores.total(tables))
    for k,g in tables.items():
        n=171 if k=="quotes"else 1024
        for j in range(0,len(g),n):output(f"duologue_{k}_{j//n+1:03d}.csv",g[j:j+n])
        assert g==list(rows(k,"duologue")),k
    scores.verify()


if __name__=="__main__":emit(Path(sys.argv[1]))
