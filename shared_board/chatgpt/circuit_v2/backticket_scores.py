"""BACKTICKET. Verify both readings and publish symbolic scores, never hidden vectors."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import backticket_run as b
from backticket_run import t,s,g,c
from education_scores import indexed,has
import report


def collect(data,i,f,a):
    site=b.path(Path(),i,f,a)
    if not has(site/"exam.json"):return
    row,x=indexed(site/"exam.json")
    v=row["config"]
    tag=dict(learner=f,seed=i,arm=a)
    assert all(v[k]==value for k,value in tag.items())
    prev,y=indexed(t.location(Path(),i,f,a)/"repeat.json")
    assert v["source"]==y and prev["proof"]["last"]==v["base"]
    assert v["tasks"]==c.seal(s.histories())and v["l2"]==.01
    assert all(g.sha(Path(__file__).with_name(n+".py"))==h for n,h in v["programs"].items())
    item=dict(**tag,initial=v["base"],source=y,tasks=v["tasks"],configuration=c.seal(v),
              first=x,forward=row["seconds"],done=0,second="pending",reverse=0.)
    if has(site/"repeat.json"):
        replay,w=indexed(site/"repeat.json")
        assert replay["config"]==v and replay["proof"]==row["proof"]
        item.update(second=w,reverse=replay["seconds"],done=1)
        for mode in s.TYPES:
            group=dict(**tag,carrier=mode)
            z=row["proof"][mode]
            assert s.audit(z["origins"],{})==z["result"]
            for src in ("traces","origins"):
                data[src].extend(dict(**group,**d)for d in z[src])
    data["fits"].append(item)


def emit():
    data=defaultdict(list)
    for f in s.u.p.FAMILIES:
        for i in (1,2,3):
            for a in s.u.ARMS:collect(data,i,f,a)
    s.check(data)
    for k,rows in data.items():
        for j in range(0,len(rows),3000):
            report.output(f"backticket_{k}_{j//3000+1:03d}.csv",rows[j:j+3000])
    print("BACKTICKET",len(data["fits"]),data["decisions"])
