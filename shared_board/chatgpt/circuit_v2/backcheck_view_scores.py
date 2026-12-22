"""BACKCHECK. Input and physical receipt verification. No text is exported."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import backcheck_view as run
from backcheck_view import prior,digest,signature,stamp,task


def emit():
    h=report.DATA
    result=defaultdict(list)
    def load(p):
        return report.read(p.relative_to(h))
    for i in (1,2,3):
        for a in task.c.ACTORS:
            p=run.folder(h,a,i)
            if not (p/"settings.json").is_file():
                continue
            full=(p/"result.json").is_file()
            done=(p/"restart.json").is_file()
            assert not done or full
            info=load(p/"settings.json")
            assert info==run.config(h,a,i)
            setup=digest(p/"settings.json")
            tag=dict(actor=a,seed=i,restored=int(done))
            root=prior.folder(h,a,i)
            rows,moves,receipt=run.validate(p,root,setup,load,full)
            result["settings"].append(dict(**tag,setup=setup,parent=info["setup"],lock=run.LOCK,
                observations=len(rows),physical=sum(r["live"] for r in moves),cases=16,
                code=signature(info["programs"]),complete=int(full),proof=digest(p/"result.json") if full else ""))
            result["choices"].extend(dict(**tag,**r) for r in rows)
            result["delivery"].extend(dict(**tag,**m) for m in moves)
            if full:
                assert load(root/"restart.json")==stamp(root,load(root/"result.json"))
                assert receipt==load(p/"result.json")
                if done:
                    assert load(p/"restart.json")==stamp(p,receipt)
                result["summary"].extend(dict(**tag,**r) for r in receipt["totals"])
    for name,entries in result.items():
        for start in range(0,len(entries),880):
            file=f"backcheck_view_{name}_{1+start//880:02d}.csv"
            report.output(file,entries[start:start+880])
            assert (report.HERE/"metrics"/file).stat().st_size<940000
    print("BACKCHECK",len(result["choices"]),len(result["delivery"]),len(result["summary"]))


if __name__=="__main__":
    emit()
