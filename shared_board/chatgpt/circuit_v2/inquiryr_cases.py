"""INQUIRYR. Additional question families crossed with surface order and repeated terms."""
from pathlib import Path
import itertools
import random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import inquiry_cases as old
from inquiry_cases import u,signature

SEED=6419593
FORM=("It concerned {n}, a {j} with a {v}.",
      "A {j} called {n} brought a {v}.",
      "A {v} was what {n}, the {j}, had.",
      "With a {v} stood the {j} named {n}.")
WORDS=(("full name","job title","object"),
       ("name","job","item"),
       ("person","occupation","thing"),
       ("name","profession","object"))
ASK=(("Stick with my instructions. Give me their {}.",
      "Stick with your written version. Give me their {}."),
     ("Use the request, skip the draft. What was the {}?",
      "Use the draft, skip the request. What was the {}?"),
     ("Which {} featured in the task I sent?",
      "Which {} featured in the page you made?"),
     ("I need the {}. Take it from my original note.",
      "I need the {}. Take it from your actual writing."))
EXTRA=tuple(tuple(f.format(w) for f in pair for w in nouns)
            for nouns,pair in zip(WORDS,ASK,strict=True))


def panel():
    rnd=random.Random(SEED)
    out=[]
    for j in range(64):
        values=list(zip(*(rnd.sample(col,2) for col in u.FRESH)))
        for side in (0,1):
            order=[values[side],values[1-side]]
            text=[u.render(FORM[(j//4)%4],v) for v in order]
            row=dict(owner=text[0],page=text[1],asks=EXTRA[j%4],
                      targets=list(order[0]+order[1]),sham=1)
            u.labels(row)
            out.append(row)
    return out


def lock():
    prior={old.contact(q) for group in itertools.chain(old.practice(),old.UNSEEN,old.spot.PANELS)
            for q in group}
    prior.update(old.contact(q) for row in u.build("learn") for q in row["asks"])
    keys=[old.contact(q) for group in EXTRA for q in group]
    assert not set(keys)&prior and len(set(keys))==21
    assert all(keys[6+j]==keys[9+j] for j in range(3))
    assert max(len(q) for row in EXTRA for q in row)<=68
    old_sheets={row[s] for p in ("lesson",*old.PANELS) for row in old.deck(p) for s in ("owner","page")}
    new=panel()
    assert not {row[s] for row in new for s in ("owner","page")}&old_sheets
    assert len({row["owner"] for row in new})==128
    assert len(set(tuple(row["targets"]) for row in new))==128
    return signature([old.lock(),SEED,EXTRA,FORM,new])


if __name__=="__main__":
    print(lock())
