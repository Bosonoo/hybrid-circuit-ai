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
2: ("982450d0ba075bd6859dad0f73111b94a698ab0ecfff790ea5d9ce5c0f36d7b0", """
11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves
11110 mismatch 11000 mismatch 11111 resolves 11110 garbled 11111 resolves 11111 resolves 11111 resolves
11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves 10000 garbled 11111 resolves
11111 resolves 11111 resolves 10000 garbled 11111 resolves 11000 mismatch 11000 mismatch 10111 wrong
11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves 10000 garbled
11111 resolves 11111 resolves 11111 resolves 11111 resolves 11000 mismatch 11111 plausible 11100 mismatch
11111 resolves 00000 incomplete 11111 resolves 11111 resolves 11111 resolves 11111 resolves 00000 incomplete
11111 resolves 11111 plausible 11111 resolves 11111 resolves 11111 resolves 10111 missing 11111 resolves
11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves
11111 plausible
"""),
3: ("fbd753b536a2046b523492eea6c7fb50b27ef6d497ebec2f22ec4fbd7ce3108e", """
11111 resolves 11111 resolves 11101 destination 11111 resolves 11111 resolves 11111 resolves 11111 resolves
11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves 11101 destination
11000 mismatch 11111 resolves 11111 resolves 11111 resolves 11111 repeated 11111 resolves 11111 resolves
11111 resolves 11111 resolves 11111 resolves 11101 destination 11111 resolves 11111 resolves 11111 resolves
11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves
11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves
11111 resolves 11111 resolves 11111 resolves 11000 mismatch 11110 garbled 11111 resolves 11111 resolves
11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves
11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves
11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves 11111 resolves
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
