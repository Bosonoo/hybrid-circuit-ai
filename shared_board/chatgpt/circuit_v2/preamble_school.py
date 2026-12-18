"""Additional depths and opposing responses for the direct decision test.

These synthetic utterances distinguish mathematical reuse of openings
from general language. Some prefixes sound awkward. A preceding "no"
with a change command, or "yes" with a keep command, counts as a reason
to ask again in this experiment. Do not use this as a grammar of consent.
"""
from itertools import product,permutations
import random
import say_school as w


SEED=17112073
EXTRA=("mixed","reversal","hesitation","doubtful")


def bank(original):
    rng=random.Random(SEED)
    present={q.casefold() for rows in original.values() for q,*_ in rows}
    pools={k:set() for k in ("yes","keep",*EXTRA)}

    def add(k,text):
        if len(text)<=47 and text.casefold() not in present:
            pools[k].add(w.title(text))

    soft=("","please ","okay, ")
    for label,prefix,actions,negative in (
           ("yes",w.OK,w.YES,"no, "),("keep",w.OLD,w.NO,"yes, ")):
        starts=[p for p in prefix if p]
        for a,b,c in permutations(starts,3):
            for verb in actions:
                text=a+b+c+verb
                add(label,text+".")
                add("doubtful",text+"?")
        for a,b in permutations(starts,2):
            for verb,clause in product(actions,(" if I agree."," later."," or wait?"," if I say so.")):
                add("hesitation",a+b+verb+clause)
        for verb,a,b in product(actions,soft,soft):
            for x in ("yes, no, ","no, yes, "):
                add("mixed",a+x+b+verb+".")
            add("reversal",a+negative+b+verb+".")
            add("reversal",a+negative+"please "+b+verb+".")

    result={"third":[]}
    sizes={}
    for name,items in pools.items():
        # No repeated string, even across the constructed conditions.
        eligible=sorted(t for t in items if t.casefold() not in present)
        sizes[name]=len(eligible)
        picked=rng.sample(eligible,min(256,len(eligible)))
        role={"yes":1,"keep":2}.get(name,-1)
        target="third" if role>0 else name
        result.setdefault(target,[]).extend(w.example(q,role) for q in picked)
        present.update(q.casefold() for q in picked)
    assert all(len(result[k])==256 for k in EXTRA),sizes
    assert all(sum(c==label for q,c,*_ in result["third"])>0 for label in (1,2))
    return result,sizes
