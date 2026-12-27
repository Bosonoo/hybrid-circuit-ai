"""PLAYHOUSE. Masked development judgements, bound to full hidden-set digests.

Order of five decisions as in ERRAND.md. No text, model or suggestion is
exposed to the actors. Zero means negative or unresolved. Include duplicates
again in the actual score. Never use these ratings to fit these cases.
"""
REVIEWS={
1: ("1d7a69a5d7f196d609bbf15cf4e140cb7ae4e5cd5f32ba1607f158e77605026d", """
10000 garbled 10000 garbled 11111 resolves 10000 garbled 11111 resolves 11111 resolves 10000 garbled
10000 garbled 10000 garbled 10000 garbled 11111 resolves 10000 garbled 11111 resolves 11111 resolves
11111 resolves 10000 garbled 10000 garbled 10000 garbled 10000 garbled 10000 garbled 11111 resolves
11111 resolves 10000 garbled 10000 garbled 11111 resolves 10000 garbled 11111 resolves 10000 garbled
10000 garbled 10000 garbled 11111 resolves 10000 garbled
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
