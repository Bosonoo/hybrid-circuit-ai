"""Compare an ordinary run with a revised contact receptor on the same actor."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import samewindow_scores as old
import airlock_run as revised
import samewindowr_run as during
import report


def emit():
    old.emit(revised,"airlock")
    rows=[]
    counts=[]
    entries=[]
    controls=[]
    load=lambda p:report.read(p.relative_to(report.DATA))
    for i in (1,2,3):
        for a in revised.pc.PARENTS:
            left=old.study.folder(report.DATA,a,i)
            right=revised.folder(report.DATA,a,i)
            if not (right/"settings.json").is_file():
                continue
            for j in range(16):
                q=revised.file(right,j)
                if not q.is_file():continue
                test=load(q)["score"]
                key=dict(actor=a,seed=i,j=j)
                counts.extend(dict(**key,**r)for r in effects(test["withdrawal"]))
                entries.extend(dict(**key,**r) for r in test["entries"])
                first=during.file(during.folder(report.DATA,a,i),j)
                if first.is_file():
                    orig=load(first)["score"]
                    x=old.details(orig)
                    y=old.details(test)
                    for b,c in zip(orig["actions"],test["actions"]):
                        controls.append(dict(**key,site=b["site"],prior=b["correct"],later=c["correct"],
                              failed=int(b["reason"]=="fail"),sent=c["sent"],matched=int(b["visible"]==c["visible"]),
                              ordinary_prev=x["ordinary"],ordinary_now=y["ordinary"]))
                p=revised.file(left,j)
                if not p.is_file():continue
                base=load(p)["score"]
                # The optical state is intentionally larger and has a different proof.
                x,y=base["summary"],test["summary"]
                assert x["kind"]==y["kind"]
                same=lambda r,k:[t[k]for t in r["actions"]]
                equal=int(all(same(base,k)==same(test,k)for k in ("visible","receipt","note")))
                row=dict(**key,kind=x["kind"],same_light_and_text=equal,
                         same_trace=int(x["history"]==y["history"]))
                for op,label in ((base,"before"),(test,"after")):
                    d=old.details(op)
                    row.update({label+"_"+k:d[k]for k in ("ticks","correct","ordinary",
                         "insufficient","unsafe","after","success","revoke","effect","extra")})
                rows.append(row)
    if entries:report.output("airlock_entries.csv",entries)
    if controls:report.output("airlock_transition.csv",controls)
    if rows:report.output("airlock_paired.csv",rows)
    if counts:report.output("airlock_control.csv",counts)


def effects(all_rows):
    for form in ("late","withdraw","layout"):
        probes=[q for q in all_rows if q["form"]==form]
        if not probes:continue
        for arm in revised.branches.ARMS:
            pre="" if arm=="both" else arm+"_"
            out=dict(form=form,arm=arm,n=len(probes))
            out.update({k:sum(q[pre+k]for q in probes) for k in (
                "press","attempt","move","cancel","effect","clear","legacy","resume","stuck")})
            out.update({k:sum(q[arm+"_"+k]for q in probes) if form=="late" else -1
                   for k in ("sham_cancel","steady_cancel","sham_effect","steady_effect")})
            yield out


if __name__=="__main__":
    emit()
