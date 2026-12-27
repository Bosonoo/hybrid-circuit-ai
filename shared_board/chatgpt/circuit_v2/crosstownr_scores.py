"""CROSSTOWNR. Keep endpoint comparisons distinct from averaged trajectory receipts."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crosstownr_receipt as r
import crosstown_scores as g
from crosstown_scores import read,sha,stamp,report,c


def emit(home):
    base=report.DATA
    table=defaultdict(list)
    for i in (1,2,3):
        ref=g.historic(home,i)
        for a in ("open","fresh"):
            d=r.directory(base,i,a)
            if not(d/"ending.json").is_file():continue
            initial=r.origin(base,i,a)
            trial=read(initial/"fit.json")
            meta,curve,_=r.load(base,i,a)
            raw=trial["curve"]
            sign=dict(seed=i,arm=a)
            rec=dict(**sign,receipt=sha(d/"ending.json"),**{k:v for k,v in meta.items()
                     if k not in ("averaged","seed","arm")})
            table["trajectory"].append(rec)
            for old,row in zip(raw,curve,strict=True):
                table["series"].append(dict(**sign,step=row["step"],old=old["monitor"],old_train=old["practice"],
                    practice=row["practice"],monitor=row["monitor"],loss=row["monitor_loss"],
                    training_loss=row["practice_loss"],margin=row["monitor_margin"],score=stamp(row),reference=stamp(old)))
            print("CROSSTOWNR",i,a,"last",raw[-1]["monitor"],curve[-1]["monitor"])
            if not(d/"repeat.json").is_file():continue
            x=read(d/"exam.json")["proof"]
            assert x==read(d/"repeat.json")["proof"]
            assert x["ref"]["receipt"]==rec["receipt"] and x["ref"]["whole"]==meta["whole"]
            assert x["ref"]["source"]==meta["source"] and sha(d/"old.json")==x["old_file"]
            g.code(x["scripts"])
            voice=x["fire"]
            assert [voice["cases"],voice["noises"],voice["passed"]]==[ref["cases"],ref["rng"],ref["passed"]]
            assert sha(d/"voices.json")==voice["file"] and stamp(read(d/"voices.json"))==voice["contents"]
            daily,exam,repeat=g.paired(d/"ordinary32000_")
            assert daily["deck"]==ref["deck"] and stamp(daily)==x["ordinary_proof"]
            assert daily["file"]==sha(d/"ordinary32000_answers.json")
            assert x["ordinary"]==daily["summary"]["all"] and daily["ref"]==x["ref"]
            for j,row in sorted(x["panels"].items()):
                s=row["score"]
                assert 0<=s["complete"]<=min(s["chosen"],s["ended"])<=114
                table["wording"].append(dict(**sign,form=j,**s,reply=stamp(row["reply"]),question=row["question"]))
            result=c.c.measure(curve,x["panels"]["0"]["score"]["raw"])
            assert x["result"]==result
            table["change"].append(dict(**sign,**result))
            g.at(table,i,a,meta["whole"],ref,voice["summary"],x["retained"],x["ordinary"],voice["items"],
                [sha(d/"exam.json"),sha(d/"repeat.json"),exam,repeat],result["delayed"])
            print("tested",i,a,result["reserved"],result["delayed"],x["ordinary"]["complete"])
    for name,rows in table.items():
        for j in range(0,len(rows),500):
            report.output(f"crosstownr_{name}_{j//500+1:03d}.csv",rows[j:j+500])


if __name__=="__main__":emit(Path(sys.argv[1]))
