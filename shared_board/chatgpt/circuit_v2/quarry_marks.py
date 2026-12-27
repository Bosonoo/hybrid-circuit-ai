"""QUARRY. Masked development judgements, bound to full hidden-set digests.

Order of five decisions as in ERRAND.md. No text, model or suggestion is
exposed to the actors. Zero means negative or unresolved. Include duplicates
again in the actual score. Never use these ratings to fit these cases.
"""
REVIEWS={
1: ("e681bb15ed09fd2ff734a4b142e11f057ce90e9ad545e4b5ca7a38f3e8e6a5b9", """
00000 garbled 00000 garbled 11000 mismatch 11111 resolves 11000 mismatch 00001 static 11000 mismatch
00000 garbled 11111 resolves 00001 asks 11000 mismatch 00001 static 11101 destination 00000 garbled
11111 resolves 11000 mismatch 11000 mismatch 00001 nohelp 10000 garbled 11000 mismatch 00000 garbled
00001 static 10000 garbled 00000 garbled 00001 static 00001 static 11111 resolves 10000 incomplete
10000 garbled 00001 static 00001 static 10000 garbled 10000 garbled 11111 plausible 10000 garbled
01000 garbled 00000 garbled 10001 nohelp 00001 static 10000 garbled 11111 plausible 10000 garbled
00000 garbled 00001 static 11000 garbled 01000 garbled 11100 garbled 11000 mismatch 10000 garbled
11000 mismatch 10000 garbled 11001 incomplete 11000 mismatch 10000 garbled 00001 static 11000 mismatch
10000 garbled 11000 mismatch 10000 garbled 11100 incomplete 11000 mismatch 11111 resolves 10000 garbled
00001 static 11000 mismatch 11000 mismatch 00001 static 11000 mismatch 00001 asks 11000 mismatch
10000 garbled 11111 plausible 00001 nohelp 11000 mismatch 11111 resolves 11001 incomplete 00001 asks
11000 mismatch 00000 garbled 00001 static 00000 garbled 10000 garbled 10000 garbled 10000 garbled
10000 garbled 10000 garbled 11000 mismatch 11001 incomplete 00001 static 00001 static 10000 garbled
11000 garbled 00000 garbled 11111 resolves 00000 garbled 11000 mismatch 11000 mismatch 00001 static
00001 asks 11000 mismatch 11001 incomplete 00001 static 01000 garbled 00000 garbled 11101 incomplete
01001 incomplete 11000 mismatch 10000 garbled 00001 asks 00001 static 10000 nohelp 10111 incomplete
11101 incomplete 11000 mismatch 01000 garbled 00000 garbled 11111 resolves 11100 incomplete 00001 static
10000 garbled 00000 garbled 10000 garbled 00001 static 11001 incomplete 00001 static 11111 resolves
11000 mismatch 00001 static 11000 mismatch 11000 mismatch 10000 garbled 10000 garbled 00001 asks
00001 static 01000 garbled 10000 garbled 11000 mismatch 10000 garbled 10000 garbled 11000 mismatch
00000 garbled 11000 mismatch 11000 mismatch 11111 plausible 00000 garbled 00001 static 11001 incomplete
11001 incomplete 00000 garbled 11001 incomplete 00000 garbled 11101 destination 11001 incomplete 11000 mismatch
11000 mismatch 11000 garbled 11111 plausible 10001 nohelp 00001 static 11000 mismatch 00001 static
01101 incomplete 10000 garbled 11001 incomplete 11001 incomplete 00000 garbled 01000 garbled
"""),
2: ("2e3e10fe3d8076ed3509489fa700a544b743fd3b90b4ebad9a604fb4c4cfe5e6", """
00001 static 11000 mismatch 10000 incomplete 00000 empty 11000 mismatch 11001 nohelp 11000 mismatch
11111 resolves 11000 mismatch 00001 static 11000 mismatch 11000 mismatch 11000 mismatch 11000 mismatch
11001 nohelp 11000 mismatch 10000 garbled 00001 static 10000 garbled 11111 resolves 00001 static
00000 empty 00001 static 11000 mismatch 00000 incomplete 10000 garbled 10000 garbled 11000 mismatch
10000 garbled 00001 static 11000 mismatch 00000 garbled 11000 mismatch 11111 resolves 10000 incomplete
10001 nohelp 11000 mismatch 11111 resolves 10001 nohelp 10000 garbled 11000 mismatch 11000 mismatch
00000 garbled 11000 mismatch 10000 mismatch 10000 incomplete 11000 mismatch 10000 garbled 10000 mismatch
11000 mismatch 11000 mismatch 00000 empty 11000 mismatch 11000 mismatch 10000 garbled 11001 nohelp
10000 incomplete 10000 garbled 11111 resolves 00001 static 11000 mismatch 11000 mismatch 11000 mismatch
11000 mismatch 00001 static 10000 garbled 11000 mismatch 00001 static 01000 nohelp 00000 incomplete
00000 empty 11111 resolves 11000 mismatch 11111 resolves 11001 nohelp 10000 incomplete 00001 static
11000 mismatch 10000 nohelp 11000 mismatch 11111 resolves 00001 static 10001 nohelp 00000 empty
10000 incomplete 11000 mismatch 00001 static 11000 mismatch 11000 mismatch 11000 mismatch 10000 garbled
01000 garbled 10000 garbled 00000 empty 11000 mismatch 00001 static 01000 garbled 11000 mismatch
11000 mismatch 11000 mismatch 10000 garbled 11100 mismatch 11000 mismatch 00000 empty 11000 mismatch
00001 static 11110 intrusion 10000 garbled 11000 mismatch 11000 mismatch 11100 garbled 11000 mismatch
11000 mismatch 00001 static 11000 mismatch 11000 mismatch 10000 mismatch 11000 mismatch 10000 garbled
11000 mismatch 11000 mismatch 11000 mismatch 11000 mismatch 11000 mismatch 11000 mismatch 00001 static
01000 garbled 11000 mismatch 01101 incomplete 11000 mismatch 11000 mismatch 11000 mismatch 11000 mismatch
11101 incomplete 11000 mismatch 11000 mismatch 11001 nohelp 11000 mismatch 11000 mismatch 11000 mismatch
10000 mismatch 11000 mismatch 11000 mismatch 11000 mismatch 10000 mismatch 10000 mismatch 11001 nohelp
11000 mismatch 11001 nohelp 00000 empty 11111 plausible 11000 mismatch 11101 incomplete 11001 nohelp
11000 mismatch 11111 plausible 11000 mismatch 11001 nohelp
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
