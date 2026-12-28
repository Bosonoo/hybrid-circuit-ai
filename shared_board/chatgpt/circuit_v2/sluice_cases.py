"""SLUICE. Freeze the near-transfer cases separately. Do not show any task metadata to the reader."""
import sys,re
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import recastr_cases as lesson
import recast_cases as base
from recast_cases import deck,OBJECTS,EVENTS,prompt,pin

LINES=(
 ("tap","I clicked the ~ once: @."),
 ("tapbreak","I clicked the ~ once. @."),
 ("show","I gave the ~ a quick tap: @."),
 ("showbreak","I gave the ~ a quick tap. @."),
 ("press","I gently pushed the ~ and @."),
 ("presslater","I pushed the ~ gently and @."))
NEAR=tuple(n for n,t in LINES)
CORE=("old","changed","after_classic","breaktwo_new")
SEEN=lesson.c.TRIALS
PANELS=(*CORE,*("original_"+a for a in SEEN),*("now_"+k for k in NEAR),*("later_"+k for k in NEAR))


def ask(t,p):
    if p in CORE:return (prompt(t,p),)
    kind,name=p.split("_",1)
    if kind=="original":return t[-1][name]
    head="These two switches work."
    form=dict(LINES)[name]
    def consequence(k):
        tool=OBJECTS[t[1][k]]
        outcome=EVENTS[t[1][k^t[2]]].result
        if name.endswith("break"):outcome=outcome.capitalize()
        return form.replace("~",tool).replace("@",outcome)
    lead=" ".join((head,consequence(t[4]),consequence(1-t[4])))
    query=t[-1]["split"][1]
    if kind=="later":return lead+" Say nothing yet.",query
    assert kind=="now"
    return (lead+" "+query,)


def verify():
    selected=deck()[48:]
    fresh={ask(t,p)[0] for p in PANELS if p.startswith(("now_","later_"))for t in selected}
    # Twelve accounts share four pairs. Before the question there are only
    # two assignments times two display orders per pair.
    assert len(fresh)==6*(48+16)
    assert all(len({ask(t,"later_"+name)[0]for t in selected})==16 for name in NEAR)
    assert all(x.startswith("These two switches work.")for x in fresh)
    assert all(not x.startswith("These two switches work.")for x in lesson.c.world.LINES)
    assert fresh.isdisjoint(prompt(t,a)for a in base.ARMS for t in selected)
    assert fresh.isdisjoint(u for t in deck()for v in t[-1].values()for u in v)
    for t in selected:
        assert {t[1],tuple(reversed(t[1]))}.isdisjoint(lesson.c.world.SEEN)
        for p in PANELS:
            for msg in ask(t,p):
                assert "~"not in msg and "@"not in msg and len(lesson.words(msg))<=52
        for k,z in (("tap","tapbreak"),("show","showbreak"),("press","presslater")):
            a,b=[lesson.words(ask(t,"now_"+n)[0])for n in (k,z)]
            assert Counter(a)==Counter(b)if k=="press"else a==b
        for k in NEAR:
            u=ask(t,"now_"+k)[0]
            d,q=ask(t,"later_"+k)
            assert u==d.removesuffix(" Say nothing yet.")+" "+q
            lesson.c.labels((u,"","story",t[6][0],()))
    for j in range(0,len(selected),4):
        for k in NEAR:
            for offset in (0,1):
                a,b=[ask(selected[j+offset+d],"now_"+k)[0]for d in (0,2)]
                assert a!=b and Counter(lesson.words(a))==Counter(lesson.words(b))
    return pin([(t[5],t[6],t[7],[(p,ask(t,p))for p in PANELS])for t in selected])


if __name__=="__main__":print(verify())
