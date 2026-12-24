"""Use the original frozen exam and export only scores and hashes for synthetic matches."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from education_scores import report,daily,has,indexed,b
from test_turntaking_public import assemble,table


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in b.ARMS:
            root=Path(f"v2worldschool{i}")/a
            if not has(root/"ordinary1000_exam.json"):continue
            w,_=indexed(root/"eval1000_repeat.json")
            daily(t,root,i,a,1000,w["proof"]["whole"])
    out=dict(synthetic=t["replies"],extra=t["shortexam"],coverage=t["cuts"])
    out.update(assemble(out,table("replies")))
    for k,rows in out.items():
        for j in range(0,len(rows),768):
            report.output("turntaking_%s_%03d.csv"%(k,1+j//768),rows[j:j+768])
    print("TURNTAKING",[(k,len(x))for k,x in out.items()])


if __name__=="__main__":emit()
