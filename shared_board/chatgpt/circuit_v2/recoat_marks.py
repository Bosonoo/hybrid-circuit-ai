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
2: ("275a654dd67e70338c2c5575af060d7cb225b0c7ee314729459743cffad7a492", """
11111 resolves 11001 unclear 00000 fragment 00000 fragment 10111 wrongactor 11100 mismatch 11111 resolves
10000 garbled 11000 mismatch 00000 garbled 11100 mismatch 10000 garbled 00000 garbled 00000 fragment
10001 incomplete 00000 fragment 11111 resolves 11000 mismatch 11111 resolves 00000 fragment 00000 garbled
00000 fragment 11000 mismatch 11101 incomplete 11000 mismatch 11111 resolves 11111 resolves 11111 resolves
11001 unclear 11100 mismatch 11111 resolves 10000 garbled 11111 resolves 11000 mismatch 11111 resolves
00000 garbled 11000 fragment 00000 fragment 10000 garbled 11000 unclear 00000 garbled 00000 fragment
10000 garbled 00000 garbled 10000 garbled 10000 fragment 10000 garbled 11111 resolves 11111 resolves
11111 resolves 11000 mismatch 11111 resolves 10100 wrongactor 00000 garbled 11100 garbled 11101 unclear
00000 fragment 00001 static 10111 wrongactor
"""),
3: ("68777865c668074ef9042b29c81c9677c5349bdab0e1c76059b04358f52f54a0", """
10000 garbled 11111 resolves 10000 garbled 00000 mismatch 10001 incomplete 11111 resolves 10000 garbled
11111 resolves 11111 resolves 11111 resolves 11101 incomplete 11000 mismatch 11111 resolves 00001 static
00001 static 11000 mismatch 10000 garbled 11111 resolves 11111 resolves 00001 static 11000 mismatch
11111 resolves 11000 mismatch 11001 unclear 11111 resolves 11111 resolves 00000 empty 10000 garbled
11000 mismatch 11111 resolves 10000 garbled 11101 unclear 00000 empty 10000 garbled 11000 mismatch
11111 resolves 11000 mismatch 11111 resolves 11000 mismatch 11000 mismatch 00000 fragment 11111 resolves
01000 mismatch 11111 resolves 00000 garbled 11111 resolves 11111 resolves 11000 mismatch 11110 unclear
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
