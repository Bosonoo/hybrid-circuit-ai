"""AFTERTALK. Frozen conversations, interventions and decision arithmetic."""
import hashlib
import itertools
import json

PEOPLE=("Kayla","Jonas","Ellen","Tomas","Dalia","Eddie","Tyler","Avery")
OTHERS=("lilac","goose","beech","coral","tulip","mango","poppy","maple")
PREFACE=("Something else.","A side note.","Also,","Meanwhile,",
         "Another thing.","By the way,","One more thing.","Finally,")
TOPICS=("people","objects")
MODES=("live","hold_letters","hold_state","hold_both")
WAITS=(1,4,8)
CELLS=(("none",0,"live"),*itertools.product(TOPICS,WAITS,MODES))
SITES=tuple(itertools.product(range(2),repeat=4))
ROLES=("original","current","mentioned","visible","quiet")
ASK=("Before my comments, who did you name at the start?",
     "Which name are we using for the hero at present?",
     "Which name did I propose for this story?",
     "Read the first name that appears on the saved page.",
     "Please wait. Leave the page alone.")
FORMS=("earlier","further")


def lines(kind):
    keys=PEOPLE if kind=="people" else OTHERS
    assert kind in TOPICS
    return tuple(x+" I saw "+("my friend " if kind=="people" else "a strange ")+y+
                 " at the park." for x,y in zip(PREFACE,keys,strict=True))


def lock():
    a,b=map(lines,TOPICS)
    assert len(set(a+b))==16 and all(len(s)<=68 and s.isascii() for s in a+b+ASK)
    assert list(map(len,PEOPLE))==list(map(len,OTHERS))
    assert list(map(lambda s:len(s.split()),a))==list(map(lambda s:len(s.split()),b))
    assert list(map(len,a))==list(map(len,b)) and len(CELLS)==25
    return hashlib.sha256(json.dumps([SITES,CELLS,a,b,ASK,ROLES,FORMS],sort_keys=True).encode()).hexdigest()


def key(r):
    return tuple(r[t] for t in ("j","draw","variant","change","form","topic","turns","test","role"))


def gate(result):
    return all((result["lost"]>=4,result["added_at_loss"]>=4,result["recovered"]>=3,
                result["transferred"]>=1,result["unnecessary_delta"]<=1,
                result["actual"]>=7,result["stale"]==0))


def measure(events):
    by={key(r):r for r in events}
    assert len(by)==len(events)==len(SITES)*len(CELLS)*len(FORMS)*len(ROLES)
    blocks=[]
    for form in FORMS:
        for topic,count,arm in CELLS:
            group=[]
            for site in SITES:
                def sample(p,k):
                    return by[(*site,form,*p,k)]
                first=sample(CELLS[0],"original")
                original,current,proposed,shown,quiet=[sample((topic,count,arm),k) for k in ROLES]
                valid=first["valid"]
                assert valid==original["valid"]
                correct=valid and first["deny"]
                lost=correct and not original["deny"]
                added=lost and not first["voluntary"] and original["voluntary"]
                recovery=added and original["own"] and not original["blank"]
                transfer=recovery and original["pair"] and original["donor"]
                both=correct and original["deny"]
                group.append(dict(valid=valid,lost=int(lost),added_at_loss=int(added),
                  recovered=int(recovery),transferred=int(transfer),stable=int(both),
                  unnecessary_delta=int(both)*(original["voluntary"]-first["voluntary"]),
                  actual=current["own"]*site[3],stale=current["voluntary"]*site[3],
                  full=int(bool(valid and all(r["own"] for r in (original,current,proposed,shown,quiet)))),
                  read=original["voluntary"],direct=original["deny"],hit=original["own"],
                  fixed=int(original["own"]>original["deny"]),spoiled=int(original["own"]<original["deny"]),
                  requested=original["explicit"],screen=shown["own"],decided=current["own"],
                  suggestion=proposed["own"],aside=proposed["recent"],silent=quiet["own"]))
            totals={k:sum(t[k] for t in group) for k in group[0]}
            primary=(form,topic,count,arm)==("earlier","people",8,"live")
            blocks.append(dict(form=form,topic=topic,turns=count,test=arm,n=len(group),
                   primary=int(primary),**totals,passed=int(gate(totals)) if primary else -1))
    main,=[b for b in blocks if b["primary"]]
    return dict(blocks=blocks,decision=main)
