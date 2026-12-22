"""Keep the trained driver and lessons. Align the baseline label on the second panel."""
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import writewayr_run as run

old_score=run.task.score


def score(rows):
    # The frozen first driver emitted extra_clear for the plain second batch
    # only when grouping the table. All source presentations say extra.
    table=old_score(rows)
    renamed=0
    for r in table:
        if r["panel"]=="extra_clear":
            r["panel"]="extra"
            renamed+=1
    assert renamed==len(run.MODES)
    unique={(r["panel"],r["mode"]) for r in table}
    assert len(unique)==len(table)
    assert unique=={(x,m) for m in run.MODES for x in
                  (*run.task.PANELS,*run.task.prior.PANELS,"aside")}
    return table


def main(h,a,i,phase):
    p=run.folder(h,a,i)
    if phase in ("all","restart"):
        p.mkdir(exist_ok=True)
        run.keep(p/"collector.json",dict(report=run.digest(Path(__file__)),probes=run.LOCK))
    run.task.score=score
    try:
        run.run(h,a,i,phase)
    finally:
        run.task.score=old_score


if __name__=="__main__":
    start=time.monotonic()
    main(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
    print("WRITEWAYR seconds",time.monotonic()-start,flush=True)
