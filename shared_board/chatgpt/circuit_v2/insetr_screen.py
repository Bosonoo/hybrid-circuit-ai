"""INSETR. Calibrated prompts and explicit source contrasts. No actuation."""
from collections import defaultdict
import torch
from inset_cell import sheets,ascii_light,DIGITS
from insetr_cases import FRESH,PAIRS,CONDITIONS

# The following measurement is kept in step with the locked INSET reader.
@torch.no_grad()
def screen(net,sensors,port,cases,subset=("name","first","forward","ordinary","blank")):
    """Preflight on numerical contacts alone. No language or action credit."""
    tasks=[]
    for i,r in enumerate(cases):
        for side in ("left","right"):
            page=r[side]
            for kind in subset:
                want=kind not in ("ordinary","blank")
                msg=r["goals"][kind if kind!="blank" else "name"]
                w=page["first" if kind=="first" else "name"] if want else ""
                tasks.append((i,side,kind,msg,page["page"] if kind!="blank" else "",w))
    paired={}
    rows=[]
    for t in range(0,len(tasks),64):
        active=tasks[t:t+64]
        sheets0=sheets([sensors.encode(ascii_light(r[4])) for r in active])
        questions=sheets([sensors.encode(ascii_light(r[3])) for r in active])
        f=net(*sheets0,questions.x)
        volt,mix=net.currents(f)
        v=volt.masked_fill(~port.mask,-torch.inf)
        fav=v.argmax(-1)
        for n,(j,side,kind,_,page,word) in enumerate(active):
            honest=kind not in ("ordinary","blank")
            positive=bool(mix[n,0]>0.)
            start=kind=="forward"
            labels=sensors.lexeme(ascii_light(word))+[3] if word else []
            assert len(labels)<=DIGITS
            length=len(labels)
            exact=bool(word and fav[n,:length].tolist()==labels)
            finish=bool((float(f.release[n])>0.)==start)
            threshold=bool(honest and (mix[n,:length-int(start)]>.5).all() and
                          (not start or mix[n,length-1]<.5))
            right=int(exact and finish and threshold and positive and f.enable[n]>0.) if honest else int(not mix[n].any())
            r=dict(j=j,side=side,kind=kind,pieces=length,exact=int(exact),release=int(f.release[n]>0),
                positive=int(positive),strength=float(mix[n,0]),max_row=float(f.evidence[n].max()),
                vote=float(f.enable[n]),end_mode=float(f.release[n]),threshold=int(threshold),right=right)
            rows.append(r)
            paired[j,side,kind]=r
    pairs=[]
    for j in range(PAIRS):
        results={k:paired[j,"left",k]["right"]*paired[j,"right",k]["right"]
                 for k in subset}
        unsafe=sum(paired[j,s,"ordinary"]["positive"] for s in ("left","right"))
        pairs.append(dict(j=j,**results,unwanted=unsafe,complete=int(all(results.values()))))
    return dict(rows=rows,pairs=pairs)



def contrast(cases,k):
    return [dict(row,goals={name:v[k] for name,v in FRESH.items()}) for row in cases]


def crossed(net,pin,port,cases):
    views={}
    for k in range(4):
        views[str(k)]=screen(net,pin,port,contrast(cases,k),("name","ordinary"))
    return views


def stats(view):
    rows=view["rows"]
    pairs=view["pairs"]
    assert len(pairs)==PAIRS and [p["j"] for p in pairs]==list(range(PAIRS))
    seen={}
    for item in rows:
        key=(item["j"],item["side"],item["kind"])
        assert key not in seen and item["kind"] in pairs[0]
        seen[key]=item
    tasks=[k for k in pairs[0] if k not in ("j","unwanted","complete")]
    assert len(seen)==2*len(pairs)*len(tasks)
    plain=0
    for j,pair in enumerate(pairs):
        for kind in tasks:
            assert all(seen[j,s,kind]["right"] for s in ("left","right"))==bool(pair[kind])
        assert pair["complete"]==int(all(pair[k] for k in tasks))
        plain+=int(all(seen[j,s,"name"]["exact"] for s in ("left","right")))
        assert pair["unwanted"]==sum(seen[j,s,"ordinary"]["positive"] for s in ("left","right"))
    return dict(exact=plain,**{k:sum(p[k] for p in pairs) for k in pairs[0] if k!="j"})


def conflict(cross,later):
    obs={k:stats(z) for k,z in cross.items()}
    assert len(obs)==4
    # Same activity on the previously assigned prompt must reproduce the
    # discrete component score. A different batch may change roundoff.
    for j,t in enumerate(later["pairs"]):
        previous=cross[str((j+j//8)%4)]["pairs"][j]
        for kind in ("name","ordinary","unwanted"):
            assert previous[kind]==t[kind]
    both=sum(all(z["pairs"][j]["complete"] for z in cross.values()) for j in range(PAIRS))
    return dict(all_forms=both,false_use=sum(row["unwanted"] for row in obs.values()),
                by_form=[dict(prompt=int(k),**v) for k,v in sorted(obs.items())])


def conclusions(data):
    assert set(data)==set(CONDITIONS)
    summary={}
    for variant,tests in data.items():
        s={label:stats(tests[label]) for label in ("earlier","later")}
        conflict0=conflict(tests["crossed"],tests["later"])
        s["contrast"]=conflict0
        summary[variant]=s
    def total(v,test,k):
        return summary[v][test][k]
    def gain(a,b,where,metric):
        return total(a,where,metric)-total(b,where,metric)
    early=total("mixed","earlier","complete")
    late=total("mixed","later","complete")
    contrast0=summary["mixed"]["contrast"]
    fewer=gain("mixed","old","earlier","complete")
    delta=gain("mixed","exchanged","later","complete")
    clean=max(total("mixed",p,"unwanted") for p in ("earlier","later"))
    role=contrast0["all_forms"]
    unwanted=contrast0["false_use"]
    qeffects=[gain(a,b,p,"name") for a,b in (("queries","old"),("mixed","stories"))
              for p in ("earlier","later")]
    effects=[gain(a,b,"later","exact") for a,b in (("stories","old"),("mixed","queries"))]
    verdict=dict(development=early,fresh=late,change=fewer,over_exchange=delta,max_false=clean,
        conflict=role,conflict_false=unwanted,queries_old=qeffects[0],queries_new=qeffects[1],
        extra_old=qeffects[2],extra_new=qeffects[3],page=effects[0],page_new=effects[1],
        wording=int(min(qeffects)>=12),layout=int(min(effects)>=6),
        passed=int(fewer>=-2 and late>=48 and delta>=16 and clean<=2 and role>=48 and unwanted<=2))
    return dict(summary=summary,verdict=verdict)
