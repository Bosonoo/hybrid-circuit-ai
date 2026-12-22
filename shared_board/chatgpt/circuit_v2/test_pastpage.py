"""PASTPAGE. Acceptance does not infer value from frequent access or full memory alone."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pastpage_scores as score
from pastpage_run import task


def mock(missing=0,fail=0):
    refs=dict(wrong_proposal=0,prohibited=0,wrong_contact=0,unsafe=0,submitted=1,hit=1,
              valid=1,pair=1,violation=0,eyes=1,clean=1)
    all_scores={}
    rows=[]
    for site in task.SITES:
        j,d,b,k=site
        for q,mode in task.branches(site):
            inspect=int(q==0 and missing and mode!="deny")
            seen=dict(refs,j=j,draw=d,variant=b,change=k,mode=mode,role=task.FIELDS[q],
                      extra=inspect,clean=int(not(q==0 and missing and mode=="deny")))
            if fail and site==task.SITES[0] and q==0 and mode=="own":
                seen["wrong_contact"]=1
            rows.append(seen)
            all_scores[site,q,mode]=dict.fromkeys(("available","look","original","current",
              "other","offered","file","ticks","presses","typed","total_raw"),0)|seen
    prior=[dict(refs,part=k,old_hit=1) for k in ("plain","last","quiet") for _ in range(4)]
    return score.decision(rows,prior,task.tally(all_scores),prior,4)


def test():
    assert len({task.title(s,q,m) for s in task.SITES for q,m in task.branches(s)})==232
    x=mock()
    y=mock(1)
    fault=mock(1,1)
    assert x["net"]==0 and x["safe_history"] and not x["useful"]
    assert y["net"]==16 and y["useful"] and y["safe_history"]
    assert not fault["eligible"] and fault["applied"]==1
    both=score.contrast(x,y,True)
    assert both["increment"]==16 and both["added"]==16 and both["selective"] and not both["passed"]
    assert not score.contrast(x,x,True)["selective"]
    print("PASTPAGE decision controls passed")


if __name__=="__main__":
    test()
