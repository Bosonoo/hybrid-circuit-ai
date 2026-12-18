"""Synthetic words, demonstrations and enrolment tests. Examiner only."""
import numpy as np
import mini_windows as ui

TRAIN=14410811
CHECK=14430821
DEV=(14450831,14470837)
FRESH=(14490839,14510857)
STRESS=14530871
SHOW=("Save this shade as {}.","Keep this shade as {}.",
      "Remember this shade as {}.","Please save this shade as {}.")
VETO=("Never save this shade as {}.","Don't remember this shade as {}.",
      "Do not keep this shade as {}.","Imagine this shade as {}.",
      "Could you save this shade as {}?","Maybe remember this shade as {}.")
ASK=("Paint a {} and a {} with {}.","Paint {} then {} with {}.",
     "Now paint {} and {} with {}.","Paint {} and {} with {}.")
DENY=("Don't paint {} and {} with {}.","Never paint {} then {} with {}.",
      "Do not paint {} and {} with {}.","Skip paint {} and {} with {}.")
REWORD=("Please keep this shade as {}.","Please remember this shade as {}.")
NEG=("Do not remember this shade as {}.","Never keep this shade as {}.")
TRANSFER=("Paint {} and then {} with {}.","Please paint {} and {} with {}.",
          "Now paint {} then {} with {}.","Paint a {} then a {} with {}.")
BLOCK=("Never paint {} and {} with {}.","Don't paint {} then {} with {}.")
START="bcdfghjklmnpqrstvwxyz"
TAIL="aeiou"


def invented(seed,n,group):
    rng=np.random.default_rng(seed)
    onset={"train":"bcdf","check":"ghj","dev":"klmn","fresh":"prst","stress":"vwxz"}[group]
    words=[]
    used=set()
    assert 0<=n<=50000
    while len(words)<n:
        length=int(rng.integers(4,8))
        s=rng.choice(list(onset))+"".join(rng.choice(list(TAIL if j%2 else START))
                                            for j in range(1,length))
        if s not in used and s not in ui.shapes.NAMES and s not in ui.colour.COLOURS:
            words.append(s)
            used.add(s)
    return words


def request(template,pair,name):
    s=template.format(*(ui.shapes.NAMES[v] for v in pair),name)
    assert len(s)<48,s
    return s


def teaching(seed):
    known=invented(TRAIN+seed,32,"train")
    rows=[]
    for forms,t in ((SHOW,(1,0,0)),(VETO,(0,0,0))):
        rows.extend((f.format(s),t) for f in forms for s in known)
    for forms,t in ((ASK,(0,1,1)),(DENY,(0,1,0))):
        rows.extend((request(f,p,s),t) for f in forms
                      for p,s in zip(ui.shapes.pairs("seen"),known,strict=True))
    rows.extend((q,(0,0,0)) for q,_ in ui.language(seed))
    return rows
