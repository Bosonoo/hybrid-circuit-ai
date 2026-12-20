"""Reconcile 32 separate phrase scans with the two pooled word scorers."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from pressrun import ARMS,SOURCES,drafts,lp,merge,read


def per_draft(matrix,names):
    """Return coverage by group and positions lost when withholding it."""
    assert matrix.shape[0]==len(names) and len(names)>1
    total=matrix.shape[1]
    all_spans=merge(matrix)
    covered=np.array(lp.coverage(all_spans),bool)
    scans=defaultdict(list)
    for k,q in enumerate(names):
        scans[q].append(k)
    used={}
    weights=np.zeros(total,np.int64)
    for group,which in scans.items():
        counts=merge(matrix[which])
        hits=np.array(lp.coverage(counts),bool)
        used[group]=(hits,int(counts.max(initial=0)))
        weights+=hits
    assert np.array_equal(weights>0,covered)
    overall=int(covered.sum())
    each={}
    for name,(hits,mx) in used.items():
        only=int((hits&(weights==1)).sum())
        each[name]=dict(words=total,matched=int(hits.sum()),unique_to_group=only,
                        covered_without=overall-only,longest=mx)
    craft=each["spindle","craft"]
    order=sorted(each,key=lambda k:-each[k]["matched"])
    return dict(words=total,covered=overall,exclusive=int((weights==1).sum()),
                craft=craft["matched"],lost=craft["unique_to_group"],
                without=craft["covered_without"],longest=int(all_spans.max(initial=0)),
                strongest="_".join(order[0]) if overall else "none",
                ties=sum(v["matched"]==each[order[0]]["matched"] for v in each.values())),each


def criteria(arm,kind,rows):
    assert len(rows)==12
    ex={k:sum(r[k] for r in rows) for k in ("words","covered","exclusive","craft","lost","without")}
    n=ex["words"]
    heavy=arm.endswith("large")
    long=kind=="long"
    above=2*ex["craft"]>n
    below=2*ex["craft"]<n
    meaningful=(10*ex["lost"]>=3*n and n>0)
    return dict(**ex,history_count=len(rows),nonempty=sum(r["words"]>0 for r in rows),
        most=above,cost30=meaningful,long_rule=int(above and meaningful) if heavy and long else "",
        short_rule=int(below) if heavy and not long else "")


def emit():
    tbl=defaultdict(list)
    for i in (1,2,3):
        root=report.DATA
        base=root/("v2pressrun"+str(i))
        parts=[]
        labels=[]
        if not any((base/(s+".json")).is_file() for s in SOURCES):
            continue
        queries,receipts=drafts(root,"after",i)
        for name in SOURCES:
            p=base/(name+".json")
            if not p.exists():
                continue
            # Register a file in the common manifest, then verify the binary and source.
            doc=report.read(p.relative_to(root))
            data,info=read(root,i,name,queries,receipts)
            assert info==doc
            parts.append(data)
            for row in info["rows"]:
                group=row["group"]
                labels.append((name,group))
                tbl["streams"].append(dict(seed=i,course=name,**row))
            tbl["checks"].append(dict(seed=i,course=name,table=doc["table"],
                    checked=doc["compare"],seconds=doc["seconds"],count=len(queries),
                    **doc["plan"]["code"]))
        if len(parts)!=2:
            continue
        assert len(labels)==32 and labels.count(("spindle","craft"))==1
        table=np.concatenate(parts)
        pos=0
        for k,s in queries.items():
            arm,length,draft=k.split("_")
            assert arm in ARMS
            meta=dict(seed=i,arm=arm,task=length,index=int(draft))
            report_row,by_source=per_draft(table[:,pos:pos+len(s)],labels)
            pos+=len(s)
            tbl["drafts"].append(dict(**meta,**report_row))
            tbl["details"+str(i)].extend(dict(**meta,course=a,lesson=b,**counts)
                                       for (a,b),counts in by_source.items())
        assert pos==table.shape[1]
        for arm in ARMS:
            for tag in ("short","long"):
                rows=[d for d in tbl["drafts"] if (d["arm"],d["task"],d["seed"])==(arm,tag,i)]
                counts=criteria(arm,tag,rows)
                tbl["summary"].append(dict(seed=i,arm=arm,task=tag,**counts))
    for name,rows in tbl.items():
        if rows:
            report.output("pressrun_"+name+".csv",rows)
    print("PRESSRUN",len(tbl["streams"]),"streams",len(tbl["drafts"]),"drafts",len(tbl["summary"]),"judgements")


if __name__=="__main__":
    emit()
