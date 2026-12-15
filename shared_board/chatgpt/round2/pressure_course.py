"""J2R. More ways to ask, matched refusals and rehearsal. No withheld panels."""
from itertools import product
import numpy as np
from lessons import words,Q
from contact_book import PRESS,POINT,HOLD,Tutor,BATCH,TICKS
from scenes import SINGLE,COLOURS,FAV,LOOK
from direct_practice import forms
from compose_book import GO
from route_book import FAMILIAR
import picture_book as picture
import spatial_book as art

SETTINGS = ("Now, ","All right, ","I need you to ","Can you please ","Would you please ",
            "Could you now ","Could you please ","If you can, ","When you can, ",
            "This time, ","Will you please ","For me, ","First, ","Okay, ")
OBJECT = ("{v}","the {v} button","the {v} one","the {v} spot","the {v} target",
          "the button in {v}","the spot marked {v}","the target that is {v}",
          "the button coloured {v}","the one that's {v}")
DO = ("click","click on","click once on","press","select","choose")
REACH = ("point at","point to","move to","move over","hover over","reach","go to",
         "move the mouse to","hover on","move the pointer to","go over to",
         "move the cursor to","put the pointer on","stop over","aim at")
EXTRAS = ("please","just once","now","for me","right now")
REFRAIN = ("Do not ","Don't ","Please do not ","Please don't ","I said not to ",
           "I don't want you to ","You should not ","You must not ","Never ","Do not ever ")
REPLAY = 24


def norm(t):
    return tuple(w.lower() for w in words(t.format(v="red",x="red")) if w[0].isalpha())


def expansion():
    press,point,stay = [],[],[]
    for verb,obj in product(DO+REACH,OBJECT):
        click = verb in DO
        dst = press if click else point
        for start in SETTINGS:
            end = "?" if start.split()[0] in {"Would","Will","Could","Can"} else "."
            dst.append(start+verb+" "+obj+end)
        for mod in EXTRAS:
            if mod=="just once" and ("once" in verb or not click):
                continue
            dst.append(verb.capitalize()+" "+obj+", "+mod+".")
        if click:
            for no in REFRAIN:
                stay.append(no+verb+" "+obj+".")
            for intro in ("Did you ","Did I ","Should I ","Why did you "):
                stay.append(intro+verb+" "+obj+"?")
        if not click:
            point.extend((verb.capitalize()+" "+obj+" without clicking.",
                          "Go ahead and "+verb+" "+obj+"."))
    for obj in OBJECT:
        press.extend(("Please give "+obj+" a click.","Could you go to "+obj+" and click?",
                      "Move over to "+obj+" and press it.","Select "+obj+" by clicking it.",
                      "Could you make a click on "+obj+"?","Please use the mouse to click "+obj+"."))
    def clean(rows):
        seen = set()
        for t in rows:
            key = norm(t)
            if key not in seen and len(words(t.format(v="red")))<=Q:
                seen.add(key)
                yield t
    return tuple(tuple(clean(rows)) for rows in (press,point,stay))


def rehearsal(d):
    # Each entry is a familiar type of earlier request. No answers or labels.
    refs = [v for v in d["novel"][:64] if v.isalpha()]
    assert refs
    a = [p.format(x=refs[i%len(refs)].capitalize()) for i,p in enumerate(forms()[2])]
    b = [p.format(p=v) for p,v in product(GO,("dog","cat"))]
    c = list(FAMILIAR.point+FAMILIAR.question+FAMILIAR.wait)
    e = [p.format(x=art.article(i)) for p,i in product(art.ONE,range(art.N))]
    for i,(x,y) in enumerate(art.TRAIN):
        e.extend(p.format(x=art.article(x),r=art.LOC[(j+i)%4],y=art.article(y)) for j,p in enumerate(art.TWO))
    f = [picture.sentence(p,t,(2,0,1)) for p,t in product(picture.PROMPTS,picture.TRAIN)]
    return (a,b,c,e,f,list(SINGLE+FAV+LOOK))


class Wider(Tutor):
    def __init__(self,d,c):
        super().__init__(d,c)
        # Half the probability on the original templates under exact cycling.
        self.early = self.choose
        self.extra = [np.array([[c.ids(p.format(v=v)) for v in COLOURS] for p in part],np.int32)
                      for part in expansion()]
        self.older = [np.array([c.ids(p) for p in rows if len(words(p))<=Q],np.int32)
                      for rows in rehearsal(d)]
        assert all(len(v)>0 for v in self.older)
        self.sizes = [len(v) for v in self.extra],[len(v) for v in self.older]

    def examples(self,j,seed):
        self.choose = self.extra if j%2 else self.early
        return super().examples(j,seed)

    def old(self,j,seed):
        r = np.random.default_rng([215337,seed,j])
        return np.concatenate([rows[r.integers(len(rows),size=REPLAY//len(self.older))]
                               for rows in self.older],axis=0)
