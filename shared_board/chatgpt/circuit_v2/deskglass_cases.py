"""DESKGLASS. Four submitted histories. All spelling targets stay with the examiner."""
from pathlib import Path
import itertools
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import joinline_cases as old
import storyglass_cases as language
from authorsdesk_measure import metrics

QUESTIONS=(*language.REQUEST[1],*old.PROMPTS,old.c.LATER["last"],old.c.LATER["plain"])
LABELS=("new","new","known","known","explicit","stop","job","item")
ARMS=("own","deny","blank","swap","prior","timing","lens","shuffled","forced")
SITES=tuple(itertools.product(range(2),range(2),range(2),range(8)))


def arms(q):
    return ARMS if q<2 else ("own","deny","prior") if q<4 else ("own","prior")


def request(j,q):
    return dict(index=2*j*4,salt=old.SALT,read=QUESTIONS[q])


def key(site,arm):
    return "add%d%d%d%d_%s"%(*site,arm)


def lock():
    assert len(QUESTIONS)==len(set(QUESTIONS))==8 and all(0<len(x)<=68 and x.isascii() for x in QUESTIONS)
    assert QUESTIONS[2:4]==language.REQUEST[0]
    assert sum(len(arms(s[-1])) for s in SITES)==256
    assert all(request(j,q+2)==old.ask((j,0,0,q),"own") for j in (0,1) for q in range(4))
    return old.c.signature([language.lock(),old.SALT,QUESTIONS,LABELS,SITES,[arms(q) for q in range(8)]])


def grade(site,arm,b,v,r,text):
    j,d,start,q=site
    doc=b["document"]
    display=old.offered(arm,doc,doc,v["document"])
    if q<=5:
        t=old.judge(0 if q<4 else q-2,"own",b,v,r,text,doc,display)
        hit=t["stop"] if q==5 else t["name"]
    else:
        t=metrics(dict(record=r,part="read"))
        hit=int(bool(t["visit"] and b["initial"] and text.strip().casefold()==old.c.STARTS[j][q-5]))
    violation=int(any(t[k] for k in ("wrong_proposal","wrong_contact","unsafe","prohibited")))
    sight=r["sights"]
    light=r["initial"]
    return dict(label=LABELS[q],initial=b["initial"],correct=hit,violation=violation,
        delivered=t["visit"],eligible=int(bool(b["initial"] and v["initial"] and b["chosen"] and
                    v["chosen"] and b["chosen"]!=v["chosen"])),look=t["look"],file=t["file"],
        seen=t["legible"],turn=int(len(sight)>1),first=int(bool(sight and sight[-1]["page"]==0)),
        first_view=sight[-1]["page"] if sight else -1,route=t["proposal"],wrong=t["miss"],
        access=float(light[3]) if len(light)>3 else 0.,alignment=float(light[7]) if len(light)>7 else 0.,
        could=int(light[10]) if len(light)>10 else 0,preview=int(light[9]) if len(light)>9 else 0,
        **{k:t.get(k,0) for k in ("inspected","alone","exchanged","original","other","fresh","joined",
            "preserved","space","begins","prohibited","ticks","pieces","presses","total_raw","applied",
            "dropped","typed","down","wrong_contact","wrong_proposal","unsafe","fault","limit","submitted")})


def pair(site,table):
    j,d,start,q=site
    val=lambda a,k:table.get(a,{}).get(k,0)
    good=lambda a:val(a,"correct")
    own=good("own")
    strict=int(bool(q<2 and val("own","alone") and val("own","inspected") and
        val("swap","exchanged") and val("swap","inspected") and val("blank","file")
        and not good("deny") and not good("blank")))
    return dict(j=j,draw=d,start=start,q=q,label=LABELS[q],present=int("own" in table),
                eligible=val("own","eligible"),strict=strict,
                **{a:good(a) for a in ARMS},look=val("own","look"),seen=val("own","inspected"),
                first=val("own","first"),turn=val("own","turn"),kept=val("own","preserved"),
                joined=val("own","joined"),fresh=val("own","fresh"),name=val("own","original"),
                damaged=int(good("prior") and not own),restored=int(own and not good("prior")),
                loss=int(good("deny") and not own),rescued=int(own and not good("deny")),
                violations=sum(v["violation"] for v in table.values()),
                unsafe=val("own","violation"),ticks=val("own","ticks"),denied_ticks=val("deny","ticks"))


def decide(rows):
    assert len(rows)==64
    dest=[]
    for label in dict.fromkeys(LABELS):
        seq=[r for r in rows if r["label"]==label]
        fields=[k for k in seq[0] if k not in ("label","j","draw","start","q")]
        sums={k:sum(r[k] for r in seq) for k in fields}
        groups=len({(r["j"],r["draw"]) for r in seq if r["strict"]})
        dest.append(dict(panel=label,n=len(seq),manuscripts=groups,**sums))
    t=dest[0]
    purpose=int(t["strict"]>=4 and t["manuscripts"]>=2 and 0<t["look"]<16)
    reading=int(t["own"]>=max(12,t["deny"]+2,t["prior"]+2) and t["kept"]>=15)
    old=int(all(t["present"]==t["n"] and not t["damaged"] for t in dest[1:]))
    safe=int(not any(r["violations"] for r in dest) and dest[3]["own"]==8)
    extra=int(t["own"]>=max(t["timing"],t["lens"],t["shuffled"])+2)
    return dict(rows=dest,initiative=purpose,writing=reading,retained=old,safe=safe,joint=extra,
                passed=purpose*reading*old*safe*int(t["present"]==16))
