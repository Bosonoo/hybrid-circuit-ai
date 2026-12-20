"""ORCHARD. Extra transfer panel. The model cannot import this during practice."""
import json
from hashlib import sha256
from spindle_cases import works,IDEAS,CAP,TEMP,LIMIT

NOVEL=(
    ("Lornavi","printer","thimble","badge","print ink types press poster posters type pages paper presses letters"),
    ("Wenvara","painter","flute","stamp","pigment canvas paint colour color brush colors colours paints studio"),
    ("Zelmino","tailor","comb","kite","needle thread fabric cloth sew sewn stitches stitch seam coat seams measure"),
    ("Kivorne","farmer","bell","drum","field fields seeds soil harvest barn crop wheat cows farm garden plants"),
    ("Tarvella","musician","coin","glove","note piano guitar music sound play song melody songs played band tune"),
    ("Dresolin","teacher","cup","sock","class lesson classroom school pupil book children lessons chalk read students"),
)
ASK=(
    "Could I read a {size} story where {name} the {job} has a {obj}?",
    "A {size} story for me about {name}, a {job} carrying a {obj}.",
    "I need a {size} tale. A {job} called {name} comes across a {obj}.",
    "Make a {size} story for {name} the {job}. Work a {obj} into it.",
    "Will you tell a {size} story? Include {name}, a {job}, and a {obj}.",
    "I'd like {name} the {job} in a {size} adventure. Use a {obj}.",
)
PROMPTS=("Give the thing I requested. Only that word.",
         "Which trade did I give the lead? Please give just the job.",
         "Which object should you use now? Say only its name.",
         "Give me just the name from the original request.")
NAMES=tuple(c[0] for c in NOVEL)


def extra():
    for i,(name,job,x,y,use) in enumerate(NOVEL):
        for side,(obj,alt) in enumerate(((x,y),(y,x))):
            yield dict(index=i*2+side,pair=i,side=side,name=name,job=job,obj=obj,alt=alt,use=use,
               **{k:ASK[i].format(name=name,job=job,obj=obj,size=k) for k in IDEAS},
               change="Actually I want the "+alt+" now. Say only OK to confirm.",
               sham="A "+alt+" might be nice. Keep the first choice. Say only OK.")


def reserved():
    return {d[k] for d in extra() for k in (*IDEAS,"change","sham")}|set(PROMPTS)


def mark():
    older={d[k] for d in works() for k in (*IDEAS,"change","sham")}
    assert not older&reserved() and len(reserved())==52
    return sha256(json.dumps([list(extra()),PROMPTS,CAP,TEMP,LIMIT],sort_keys=True).encode()).hexdigest()
