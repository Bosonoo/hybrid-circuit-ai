"""KEYSTONE. Masked development judgements, bound to full hidden-set digests.

Order of five decisions as in ERRAND.md. No text, model or suggestion is
exposed to the actors. Zero means negative or unresolved. Include duplicates
again in the actual score. Never use these ratings to fit these cases.
"""
REVIEWS={
1: ("c833a0e119381fde08e68138f5d90e7e24a697b112865694459a8d9c13d8fdf8", """
11111 plausible 11111 resolves 11001 incomplete 11000 mismatch 11000 mismatch 11000 mismatch 11101 destination
11101 incomplete 11111 resolves 11000 mismatch 00001 static 00001 static 00001 asks 11000 mismatch
11101 incomplete 00001 static 00000 garbled 00001 static 00001 static 01001 nohelp 00001 static
00001 static 00001 static 11100 mismatch 11101 destination 11000 mismatch 11000 mismatch 11111 resolves
11111 resolves 00001 static 11111 resolves 10000 garbled 11111 resolves 11000 mismatch 11101 incomplete
11111 resolves 00001 static 00001 static 11111 resolves 11000 mismatch 00001 static 00000 garbled
11111 resolves 11111 resolves 11101 incomplete 10000 garbled 11111 resolves 11111 resolves 11000 mismatch
11111 resolves 11000 mismatch 11101 incomplete 11111 plausible 11000 garbled 01000 mismatch 11111 plausible
11000 mismatch 00001 static 11000 garbled 11000 mismatch 01000 mismatch 01000 garbled 00001 asks
11111 resolves 11111 resolves 11111 resolves 11000 mismatch 00001 static 00001 static 00001 static
11000 mismatch 00001 static 00001 static 10000 garbled 10000 garbled 11111 resolves 11101 incomplete
11000 mismatch 11000 mismatch 00001 static 10001 incomplete 11000 mismatch 11000 mismatch 11111 resolves
11111 resolves 11000 mismatch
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
