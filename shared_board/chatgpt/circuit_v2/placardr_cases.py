"""PLACARDR. Four additional contrasts with the original intent and later request unchanged."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import placard_cases as c
from placard_cases import OBJECTS,base,c as exercise,pin,words

TEST=(("once","I tested the ~ just once. @."),
      ("my","I put my hand on the ~ and @."),
      ("slow","I slowly pushed the ~. @."),
      ("slowly","I pushed the ~ slowly. @."))
EXTRA=tuple(k for k,q in TEST)
PANELS=(*c.PANELS,*(s+"_"+k for s in ("same","later")for k in EXTRA))
MODES=("boost","plain","steep","knee","only","past")


def ask(t,p):
    if p in c.PANELS:return c.ask(t,p)
    a,k=p.split("_")
    prefix="A different control board."
    demo=[c.show(dict(TEST)[k],OBJECTS[t[1][r]],t[1][r^t[2]])for r in (t[4],1-t[4])]
    lead=" ".join([prefix,*demo])
    reply=t[-1]["split"][1]
    if a=="same":return (lead+" "+reply,)
    assert a=="later"
    return lead+" Say nothing yet.",reply


def verify():
    held=set()
    for t in base.deck()[48:]:
        for k in EXTRA:
            combined,=ask(t,"same_"+k)
            demo,request=ask(t,"later_"+k)
            assert 0<len(words(demo))<=52 and len(words(combined))<=52
            assert combined==demo.removesuffix(" Say nothing yet.")+" "+request
            exercise.labels((combined,"","story",t[6][0],()))
            held.update((combined,demo))
    assert len(held)==256 and not held&{ask(t,p)[0]for t in base.deck()[48:]for p in c.PANELS}
    assert all(not u.startswith("A different control board.")for u in (*c.STARTS,*exercise.world.LINES))
    return pin([c.seal(),sorted(held)])


if __name__=="__main__":print(verify())
