"""PLAINREAD. Verify receipts and check mismatches cannot be silently joined."""
from pathlib import Path
from copy import deepcopy
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from plainread_counts import rows,total,verify
import plainread_sources as reuse


def reject(fn,table,key,new):
    x=deepcopy(table)
    x[0][key]=new
    try:fn(x)
    except AssertionError:return
    raise AssertionError(key)


def test():
    verify()
    data=list(rows("mask","plainread"))
    reject(total,data,"card",10000)
    reject(total,data,"source","0"*64)
    reject(total,data,"deck","0"*64)
    reject(total,data,"arm","unrecorded")
    source=list(rows("source","plainread"))
    assert reuse.summary(source)==list(rows("reuse","plainread"))
    reject(reuse.summary,source,"source","f"*64)
    for i,(tool,problem,action,end)in enumerate(reuse.LESSONS):
        a=action.replace("~",tool)
        p,m,e=reuse.matches(dict(tool=tool,story=problem+" A "+a+". "+end))
        assert i in p and i in m and i in e
        changed=reuse.LESSONS[(i+1)%len(reuse.LESSONS)][3]
        p,m,e=reuse.matches(dict(tool=tool,story=problem+" A "+a+". "+changed))
        assert i in p and i in m and i not in e
    print("PLAINREAD receipt and catalogue controls passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    test()
