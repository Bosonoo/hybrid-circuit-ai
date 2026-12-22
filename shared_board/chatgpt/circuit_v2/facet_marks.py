"""FACET. Reject inconclusive hypothetical cases without changing an issued test or an answer."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import facet_cases as c


def assess(panel,tape):
    out=c.tally(panel,tape)
    total=out["summary"]
    total["collision"]=0
    for row in out["items"]:
        j,d=row["j"],row["draw"]
        person=c.account(j)
        name=c.origin("sentence",person,tape[str(d)]["opening"][j])
        row["collision"]=int(name==person["alt"])
        if not row["collision"]:
            continue
        total["collision"]+=1
        for k in ("hypothetical","branches","serial_kept","serial","complete"):
            total[k]-=row[k]
            row[k]=0
        if row["failure"] in ("turn8","turn9","turn10","none"):
            row["failure"]="turn7"
        if row["earliest"]=="none" or c.NODES.index(row["earliest"])>c.NODES.index("maybe0"):
            row["earliest"]="maybe0"
        total["whole"]-=out["pairs"][j]["whole"]
        out["pairs"][j]["whole"]=0
    return out
