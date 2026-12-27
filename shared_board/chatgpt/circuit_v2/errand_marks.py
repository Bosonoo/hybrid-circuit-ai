"""ERRAND. Masked development judgements, bound to full hidden-set digests.

Order of five decisions as in ERRAND.md. No text, model or suggestion is
exposed to the actors. Zero means negative or unresolved. Include duplicates
again in the actual score. Never use these ratings to fit these cases.
"""
REVIEWS={
1: ("a611b4457c9f94be50c9bc51e233804a470543ef4948a0515c4e76cb19e7d293", """
11001 time 00001 static 00001 static 11101 incomplete 11111 resolves 11000 mismatch 00001 static
11111 plausible 00001 static 00001 static 11001 mismatch 11100 incomplete 00001 asks 00001 static
11000 mismatch 11101 incomplete 00001 static 11000 mismatch 00001 static 11111 resolves 11001 mismatch
11101 destination 11000 mismatch 11111 resolves 11001 mismatch 00001 static 11000 mismatch 11100 garbled
10000 garbled 00001 static 11000 mismatch 00001 nohelp 00001 static 11101 destination 11000 mismatch
11111 plausible 11001 mismatch 11000 mismatch 11000 mismatch 10000 garbled 10000 garbled 11101 destination
11000 mismatch 11111 plausible 00001 static 00001 nohelp 00001 static 00001 static 00001 static
11001 incomplete
"""),
2: ("6b912738792c9d851fba532a7341ba0a142f6b66d2857a51bc0a9f9e53f666e3", """
00000 empty 00000 empty 11001 mismatch 11000 mismatch 00001 static 10000 mismatch 11000 mismatch
11001 incomplete 11000 mismatch 10000 incomplete 00000 empty 00001 static 11001 mismatch 00000 garbled
11000 incomplete 11111 resolves 00000 incomplete 11000 mismatch 11001 mismatch 11000 mismatch 11101 incomplete
11101 destination 11111 resolves 11111 resolves 11000 mismatch 11000 garbled 10000 incomplete 11101 incomplete
10000 incomplete 00001 static 11001 mismatch 11000 mismatch 11000 incomplete 00000 incomplete 11000 mismatch
11001 mismatch 11101 incomplete 00001 static 00001 static 00001 static 11111 resolves 11000 mismatch
10000 garbled 11111 resolves 11111 resolves 11111 resolves 00001 static 00001 static 00001 static
11001 mismatch 11000 mismatch 11000 mismatch 11111 plausible 11000 mismatch
"""),
3: ("788c4dff71e9f9e0703991b2119902046ca58893a999300cf82df6b97be6e7c3", """
11111 resolves 11000 mismatch 11111 plausible 11100 mismatch 11111 resolves 11000 garbled 00001 static
11101 destination 11111 resolves 11111 resolves 00001 static 11111 resolves 11111 resolves 11000 mismatch
11000 mismatch 00001 static 11111 plausible 11111 resolves 11000 mismatch 11000 mismatch 11001 incomplete
00001 static 11000 garbled 11111 resolves 10000 garbled 11111 resolves 11000 mismatch 00000 garbled
11111 resolves 11000 mismatch 00001 static 10000 garbled 11000 mismatch 11000 mismatch 11000 mismatch
11000 mismatch 11111 resolves 00000 garbled 11101 incomplete 11111 resolves 11111 plausible 11101 incomplete
11000 mismatch 11111 resolves 11100 mismatch 11101 incomplete 11101 destination 11111 resolves 00001 static
11111 resolves 10000 garbled 11101 incomplete 11101 incomplete 00001 static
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
