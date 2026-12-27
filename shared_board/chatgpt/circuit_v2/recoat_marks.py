"""RECOAT. Masked development judgements, bound to full hidden-set digests.

Order of five decisions as in ERRAND.md. No text, model or suggestion is
exposed to the actors. Zero means negative or unresolved. Include duplicates
again in the actual score. Never use these ratings to fit these cases.
"""
REVIEWS={
1: ("4691842ff0ef3c8db01fe6aa00b0d8002db4bea096f0229363d7f5cf085ec558", """
00000 fragment 11000 mismatch 11111 resolves 10111 wrongactor 11111 resolves 11111 resolves 11001 unclear
00000 fragment 10000 garbled 00000 garbled 11111 resolves 11111 resolves 11100 garbled 10000 garbled
11111 resolves 00000 empty 11000 unclear 11111 resolves 11101 incomplete 00000 fragment 11000 mismatch
00000 fragment 11111 resolves 10000 garbled 11000 mismatch 10000 garbled 11111 resolves 10000 garbled
11000 garbled 11111 resolves 11100 garbled 00000 empty 11000 mismatch 11111 resolves 11111 resolves
11111 resolves 00000 fragment 11000 mismatch 11111 resolves 11111 resolves 11111 resolves 11111 resolves
10000 garbled 11111 resolves 11000 mismatch 00000 fragment 11111 resolves 10000 mismatch 11000 garbled
10000 garbled 11000 mismatch 11101 incomplete 11111 resolves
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
