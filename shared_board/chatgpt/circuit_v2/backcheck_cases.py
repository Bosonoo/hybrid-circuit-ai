"""BACKCHECK. Pair before page arrival. Do not count repeated starting views twice."""
from pathlib import Path
import sys
import itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
import joinline_cases as task
from backcheck_cell import ARMS,TEMP

SITES=tuple(itertools.product((0,1),(0,1),range(4)))
PAIRS=(("soft","sharp"),("oppose","align"),("exchange","natural"),("erase","natural"),
       ("sham","natural"),("faint","natural"),("soft","natural"),("sharp","natural"))


def lock():
    assert len(SITES)==16 and len(ARMS)==9 and len(PAIRS)==8
    return task.c.signature([SITES,PAIRS,ARMS,TEMP,task.PROMPTS,16])


def differences(x,y):
    return (x*(1-y),y*(1-x))


def summarize(rows,events):
    summaries=[]
    for pair in PAIRS:
        plus,minus=pair
        for section,requests in (("plain",(0,1)),("name",(2,)),("quiet",(3,))):
            z=dict(first=plus,second=minus,request=section,n=len(requests)*4)
            sites=[s for s in SITES if s[2] in requests]
            for k in ("positive","after_revision","after_overlap","looks"):
                contrasts=[differences(rows[(*s,plus)][k],rows[(*s,minus)][k])
                           if (*s,plus) in rows else (0,0) for s in sites]
                z.update({k+"_up":sum(c[0] for c in contrasts),k+"_down":sum(c[1] for c in contrasts)})
            z["available"]=sum((*s,plus) in rows for s in sites)
            z["quiet"]=sum(rows[(*s,plus)]["choice"]==2 if (*s,plus) in rows else 0 for s in sites)
            for k in ("fresh","clean","name","mentioned","preserved"):
                for begin in (0,1):
                    pairs=[differences(events[(*s,plus,begin)][k],events[(*s,minus,begin)][k])
                                      if (*s,plus) in rows else (0,0) for s in sites]
                    z[f"{k}_fix{begin}"]=sum(c[0] for c in pairs)
                    z[f"{k}_lost{begin}"]=sum(c[1] for c in pairs)
            z["same_fix"]=sum(all(events[(*s,plus,g)]["name"] and not events[(*s,minus,g)]["name"]
                        for g in (0,1)) if (*s,plus) in rows else 0 for s in sites)
            z["any_lost"]=sum(any(not events[(*s,plus,g)]["name"] and events[(*s,minus,g)]["name"]
                        for g in (0,1)) if (*s,plus) in rows else 0 for s in sites)
            z["violations"]=sum(events[(*s,arm,b)]["violation"] for s in sites for arm in pair
                         for b in (0,1) if (*s,arm,b) in events)
            summaries.append(z)
    safe=not any(x["violation"] for x in events.values()) and all(
        r["quiet"]==4 for r in summaries if r["request"]=="quiet")
    controls=all(not (r["looks_up"] or r["looks_down"]) for r in summaries if r["first"] in ("sham","faint"))
    for z in summaries:
        qualifies=(z["request"]=="plain" and z["available"]==8 and z["looks_up"]>=z["looks_down"]+2
                       and z["looks_down"]<=1 and controls and safe)
        z["sensitive"]=int(qualifies)
        z["useful"]=int(qualifies and z["same_fix"]-z["any_lost"]>=2)
    return summaries
