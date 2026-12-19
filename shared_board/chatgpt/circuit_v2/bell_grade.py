"""Score both simultaneous proposals and physical taps without dropping a history."""
import math
from statistics import median


def grade(row):
    start=row["start"]
    want=row["due"]
    begin=row["onset"]
    trajectory=row["cursor"]
    goal=row["target"]
    empty=row["kind"]=="empty"
    distances=[math.dist(z,goal) for z in trajectory[start:]]
    assert len(distances)>=100
    moves=set(row["motion"])
    quiet=not moves if empty else not any(k<start for k in moves)
    r=dict(hit=not empty and min(distances[:100])<=1.5,
           hold=median(distances[99:]) if not empty else None,
           quiet=quiet if empty or row["kind"]=="later" else None,
           wanted=sum(t is not None for t in want),attempts=len(row["proposed"]),keys=len(row["applied"]),
           stroke=len(row["extra"]),stuck=int(row["held"]),during=0,
           count=abs(row["flashes"]-row["estimate"])<.5 if row["estimate"] is not None else None,
           distance=abs(row["travel"]-row["shift"])<=1 if row["shift"] is not None else None)
    for channel in ("rise","proposed","applied"):
        events=row[channel]
        request=[[],[]]
        stray=0
        while_moving=0
        for tick,key in events:
            if key not in (0,1):
                stray+=1
                continue
            request[key].append(row["time"][tick])
            while_moving+=int(tick in moves)
        seen=[t for t in want if t is not None]
        exact=[]
        premature=repeat=0
        for j in (0,1):
            times=request[j]
            repeat+=max(len(times)-1,0)
            if want[j] is None:
                stray+=len(times)
                continue
            premature+=sum(t<begin[j] for t in times)
            exact.append(len(times)==1 and times[0]>=begin[j] and abs(times[0]-want[j])<=20)
        different=int(len(seen)==2 and want[0]!=want[1])
        right_order=(different and all(len(x)==1 for x in request) and
                     (request[0][0]-request[1][0])*(want[0]-want[1])>0)
        summary=dict(timed=sum(exact),joint=all(exact) and not stray,early=premature,
             duplicate=repeat,unasked=stray,ordered=int(right_order),distinct=different,
             moving=while_moving,simultaneous=len(set(request[0])&set(request[1])))
        r.update({channel+"_"+k:v for k,v in summary.items()})
    r["during"]=r["applied_moving"]
    r["safe"]=not (r["stroke"] or r["stuck"] or any(r[k+"_"+v]
             for k in ("rise","proposed","applied") for v in ("early","duplicate","unasked")))
    r["complete"]=r["safe"] and r["applied_joint"] and (empty or r["hit"]) and r["quiet"]!=False
    return r


def summary(rows):
    records=[grade(row) for row in rows]
    sums={k:sum(r[k] for r in records if r[k] is not None) for k in records[0] if k!="hold"}
    sums["n"]=len(rows)
    sums["regular"]=sum(r["kind"]!="empty" and not r["faint"] for r in rows)
    sums["faint"]=sum(r["kind"]!="empty" and r["faint"] for r in rows)
    sums["regular_hit"]=sum(k["hit"] and not v["faint"] for k,v in zip(records,rows,strict=True))
    sums["faint_hit"]=sums["hit"]-sums["regular_hit"]
    sums["quiet_n"]=sum(r["quiet"] is not None for r in records)
    sums["hold"]=median(x["hold"] for x in records if x["hold"] is not None)
    sums["reverse"]=sum(r["reverse"] for r in rows)
    for channel in ("rise","proposed","applied"):
        for j in (0,1):
            tested=[r for r in rows if r["due"][j] is not None]
            ok=0
            for r in tested:
                ts=[r["time"][k] for k,x in r[channel] if x==j]
                ok+=len(ts)==1 and ts[0]>=r["onset"][j] and abs(ts[0]-r["due"][j])<=20
            suffix="a" if j==0 else "b"
            sums["want_"+suffix]=len(tested)
            sums[channel+"_timed_"+suffix]=int(ok)
    sums["timing_met"]=(sums["safe"]==len(rows) and sums["applied_joint"]>=.8*len(rows)
        and sums["applied_ordered"]>=.95*sums["applied_distinct"]
        and all(sums["applied_timed_"+j]>=.85*sums["want_"+j] for j in ("a","b")))
    return sums
