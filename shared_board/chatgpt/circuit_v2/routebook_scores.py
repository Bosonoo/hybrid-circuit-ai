"""Recompute ROUTEBOOK from the two fresh exams and immutable synthetic answer tapes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import routebook_read as r
from routebook_read import w,split,c
from test_routebook_public import summarize
import report


def emit(home,trial):
    record={"runs":[],"visits":[]}
    for i in (1,2,3):
        tok,mask,letters,seen,labels=r.prepare(home,i)
        for a in r.ARMS:
            d=trial/f"v2routebook{i}"/a
            if not (d/"repeat.json").exists():continue
            first,second=[w.read(d/(p+".json"))for p in ("exam","repeat")]
            proof=first["proof"]
            assert second["proof"]==proof and proof["scripts"]==r.code()
            assert proof["fixed"]==c.audit()==r.PIN and proof["mask"]==w.stamp(mask.tolist())
            assert proof["observed"]==w.stamp(seen) and proof["gold"]==w.stamp(labels)
            assert proof["rolls"]==r.freeze(r.rolls())
            ref=proof["ref"]
            assert ref["seed"]==i and ref["split"]==a
            base=r.prior(trial,i,a,ref)
            assert proof["earlier"]==(w.stamp(base)if base else "")
            if base:assert proof["layout"]==base["clock"]["layout"]
            tape=d/"library.json"
            assert proof["library"]==w.digest(tape)
            raw=w.read(tape)
            assert proof["free"]==w.stamp(raw["free"])
            rows=r.compare(raw,tok,mask,letters,base)
            assert rows==proof["results"]
            key=dict(seed=i,arm=a)
            record["runs"].append(dict(**key,exam=w.digest(d/"exam.json"),repeat=w.digest(d/"repeat.json"),
                       library=proof["library"],whole=ref["whole"],raw=proof["free"],cases=r.PIN,
                       steps=proof["steps"],code=w.stamp(proof["scripts"]),stimulus=proof["observed"],
                       rolls=proof["rolls"],legal=proof["mask"],original=proof["earlier"],
                       heat=max(first["high"],second["high"]),seconds=first["seconds"]+second["seconds"]))
            record["visits"].extend(dict(**key,**x)for x in rows)
    record.update(summarize(record))
    for name,rows in record.items():
        for j in range(0,len(rows),288):
            report.output(f"routebook_{name}_{j//288+1:03d}.csv",rows[j:j+288])
    for q in record["evidence"]:
        print(q["seed"],q["arm"],q["part"],q["journeys"],q["worker"],q["event"],q["visits"],q["following_both"])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home,trial=map(Path,sys.argv[1:3])
    emit(split(home,trial),trial)
