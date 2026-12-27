"""PLAYHOUSE. Masked development judgements, bound to full hidden-set digests.

Order of five decisions as in ERRAND.md. No text, model or suggestion is
exposed to the actors. Zero means negative or unresolved. Include duplicates
again in the actual score. Never use these ratings to fit these cases.
"""
REVIEWS={
1: ("7c4be7566eb95a5a0d723c71197eaca36bfe0627dd3a8acba732c5ac2cd9a805", """
11111 resolves 11111 resolves 11111 resolves 01000 nohelp 11111 resolves 11111 resolves 11000 mismatch
11111 resolves 11000 mismatch 11111 resolves 11111 resolves 11111 resolves 00001 static 11000 mismatch
11111 resolves 10000 garbled 11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves
11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 plausible 11111 resolves 11111 resolves
11110 garbled 11110 garbled 11110 garbled 11111 resolves 11111 resolves 11111 resolves 11111 resolves
11111 resolves 10000 garbled 11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves
01000 garbled 11111 resolves 11111 resolves 01000 nohelp 11111 resolves 11111 resolves 11111 resolves
11111 resolves 11111 plausible 11111 resolves 00001 static 11111 resolves 11111 resolves 11111 resolves
11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 repeated 10000 garbled
11111 resolves 11111 resolves 11111 plausible 11111 resolves 11111 resolves 11111 resolves 11110 garbled
10000 garbled 11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves
"""),
}


def marks(i):
    signature,body=REVIEWS[i]
    values=body.split()
    assert not len(values)%2
    out=[]
    for flags,tag in zip(values[::2],values[1::2],strict=True):
        assert len(flags)==5 and set(flags)<={"0","1"}and tag.isalpha()
        out.append(dict(zip(("need","use","applies","resolves","clear"),map(int,flags),strict=True),reason=tag))
    return signature,out
