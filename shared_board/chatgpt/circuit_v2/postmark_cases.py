"""Deterministic splits. No name lists are used by the actor."""
import itertools
import random
import string

LETTERS=string.ascii_lowercase
FAMILIAR=("nia","sam","eli","tom","joy","may","kit","max")
DOUBLED=("llx","xll","lll","iij","jji","aab","zzz","bcc")
rest=["".join(t) for t in itertools.product(LETTERS,repeat=3) if "".join(t) not in FAMILIAR+DOUBLED]
random.Random(92173).shuffle(rest)
TARGETS=FAMILIAR+DOUBLED+tuple(rest[:16])
SCHOOL=tuple(rest[16:4112])
assert len(set(TARGETS+SCHOOL))==4128
del rest
LIMIT=600


def visits():
    for tag,delay,drop in (("quick",0,False),("late",16,False),("retry",0,True),("both",16,True),
                           ("timer",0,False),("timerlate",16,False),("wrong",0,False),("covered",0,False)):
        for i,name in enumerate(TARGETS):
            yield tag,952310+i,i,name,i%2,delay,drop
