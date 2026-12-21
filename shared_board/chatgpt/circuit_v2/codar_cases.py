"""CODAR adds an unseen length, leaving the complete previous course as it was."""
from random import Random
from coda_cases import block,fresh,chosen,material as original,sig,COUNTS as PRIOR
from coda_fit import SEAL as OLD

EXTRA=62830091
COUNTS=dict(**PRIOR,five=12)


def material(h):
    tests,course,prior,stamp=original(h)
    assert sig(stamp)==OLD
    _,tok=chosen(h)
    names=[n.capitalize() for n in fresh(45000)[25000:] if len(tok.encode(n.capitalize()).ids)==5]
    g=Random(EXTRA)
    g.shuffle(names)
    # Check only the tokenizer and detector constraints used in the prior course.
    tests["five"]=block(names[:12],True,EXTRA)
    assert len({r["hero"] for q in tests.values() for r in q})==sum(COUNTS.values())
    for r in tests["five"]:
        word=tok.encode(r["hero"]).ids
        assert len(word)==5 and r["changed"]!=r["hero"]
        for label in ("start","end","replacement"):
            ids=tok.encode(r[label]).ids
            assert len(ids)<=11
            if label!="replacement":
                assert ids[:5]==word
        for label in ("write","check","aside","change","reply","quiet"):
            assert len(r[label])<=72
    return tests,course,prior,dict(prior=OLD,five=sig(tests["five"]))
