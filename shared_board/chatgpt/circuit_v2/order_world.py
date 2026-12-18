"""Held matched pairs. The simulator renders both sides as ordinary pages."""
from itertools import permutations
import numpy as np
import alias_school as school


TRAIN=15011423
ORIGINS={"dev":15031427,"fresh":15051433}
CASES=("permuted","inside","trailing","negated","quoted","cancelled","discussed")


def practise(seed):
    names=school.invented(TRAIN+seed,32,"train")
    return [form.format(w) for form in school.SHOW for w in names]


def wrong_order(form):
    words=form.split()[:-1]
    order=tuple(w.lower() for w in words)
    return [" ".join(p).capitalize()+" {}." for p in permutations(order) if p!=order]


def pairs(split):
    origin=ORIGINS[split]
    rng=np.random.default_rng(origin)
    words=school.invented(origin,1024,split)
    forms=school.SHOW if split=="dev" else school.REWORD
    # Every non-identity permutation of every prefix, repeated to
    # 640 pairs in total. Keep the final spelling in its original role.
    perm=[(t,u) for t in forms for u in wrong_order(t)]
    rng.shuffle(perm)
    deck=[("permuted",*perm[j%len(perm)]) for j in range(640)]
    for j,rule in enumerate(CASES[1:]):
        for i in range(64):
            form=forms[i%len(forms)]
            body=form[:1].lower()+form[1:]
            stem=body[:-1]
            wrong={"inside":form.replace(" shade","? shade"),
                   "trailing":form[:-1]+"?.",
                   "negated":"Do not "+body,
                   "quoted":"He said "+body,
                   "cancelled":form+" Cancel.",
                   "discussed":"Can we "+stem+"?"}[rule]
            deck.append((rule,form,wrong))
    rng.shuffle(deck)
    readings=[]
    labels=[]
    for (kind,a,b),w,c in zip(deck,words,rng.permutation(1024)%10,strict=True):
        yes=a.format(w)
        no=b.format(w)
        assert yes!=no and max(len(yes),len(no))<=47,(yes,no)
        readings.append((0,int(c),w,yes,no))
        labels.append(kind)
    assert len({v[4] for v in readings})==len(readings)
    return readings,labels
