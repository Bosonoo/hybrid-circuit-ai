"""V2PAIRSR practice grammar only. Share the context around all four meanings."""
import argparse
from functools import lru_cache
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np

import word_pairs as pairs
import word_world as env


OPENINGS=(("","."),("","."),("please ","."),("can you ","?"),
          ("can you ","?"),("will you ","?"),("would you ","?"),("can you ","?"),
          ("now ","."),(""," now."),("first ","."),("","!"),("please ","!"),
          (""," here."),("just ","."),("first ","!"))
# Noun phrases and noun denials deliberately include the development
# vocabulary 'avoid' and 'no'. We still exclude all exact evaluation strings.
NOUN=("it","this","that","the dot","the spot","the light","the little spot",
      "the point","that mark","this button","that target","the icon","the lamp",
      "the bright shape","this spot","the object","the square","that little light")


def example(r):
    noun=r.choice(NOUN)
    key=r.choice(("click","tap","press","click","tap"))
    move=r.choice(("drag","move","pull","carry"))
    quantity=key+"es" if key=="press" else key+"s"
    stem=r.choice((f"{key} {noun}", f"{key} {noun}", f"{key} {noun} once",
            f"{key} once on {noun}", f"give {noun} a {key}",f"single {key} {noun}",
            f"give {noun} one {key}", f"{key} on {noun}"))
    twice=r.choice((f"double {key} {noun}",f"double {key} on {noun}",f"{key} {noun} twice",
            f"{key} twice on {noun}",f"give {noun} two {quantity}",f"do two {quantity} on {noun}",
            f"{key} {noun} two times"))
    drag=r.choice((f"{move} {noun}",f"{move} {noun} over",f"{move} {noun} across",
                 f"{move} {noun} there",f"take {noun} over"))
    opening,end=OPENINGS[int(r.integers(len(OPENINGS)))]
    if end=="?":
        denial=r.choice(("not ","never ","imagine you ","think about how to ",
                         "discuss how to ","just discuss how to ","not try to ","not yet "))
    else:
        denial=r.choice(("do not ","don't ","never ","never ever ","imagine you ",
                         "think about how to ","discuss how to ","do not try to ",
                         "do not even ","do not yet ","don't ever ","do not actually "))
    block=denial+r.choice((stem,twice,drag))
    if r.random()<.4:
        if end!="?" and r.random()<.55:
            block="no "+r.choice((f"{quantity} on {noun}",f"double {key} on {noun}",
                                  f"double {key}",f"{key}",f"moving {noun}",f"dragging {noun}"))
        else:
            block=r.choice(("avoid ","avoid ","discuss ","imagine "))+r.choice(
                (f"a {key} on {noun}",f"{quantity} on {noun}",f"a double {key} on {noun}",
                 f"a double {key}",f"a {key}",f"moving {noun}",f"dragging {noun}"))
    return [pairs.title(opening+word+end) for word in (block,stem,twice,drag)]


@lru_cache(maxsize=1)
def exclude():
    return pairs.forbidden()


def practice(seed,group):
    if group<2:
        return pairs.practice(seed,group)
    r=np.random.default_rng(env.PRACTICE+1009*group+seed+331)
    avoid=set(exclude())
    words=[]
    while len(words)<128:
        row=example(r)
        if any(x in avoid or len(x)>46 for x in row):
            continue
        words.extend(row)
        avoid.update(row)
    order=r.permutation(128)
    return [words[i] for i in order],order%4


def validate():
    pairs.validate()
    for seed in (1,2,3):
        for group in range(8):
            words,labels=practice(seed,group)
            assert np.array_equal(np.bincount(labels),[32]*4)
            assert exclude().isdisjoint(words)
            if group>=2:
                for punctuation in ("?","!","."):
                    assert len(set(np.bincount(labels[np.array([w.endswith(punctuation) for w in words])],
                                               minlength=4)))==1


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name")
    p.add_argument("--checkpoint")
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    if not a.name and not a.checkpoint:
        validate()
        print("V2PAIRSR. All 24 lessons checked against held, hard and permission cases.")
    else:
        assert a.name and a.checkpoint
        import teach_pairs
        import balance
        teach_pairs.train(a,balance)
