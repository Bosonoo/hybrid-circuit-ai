"""COUNTERPOINT. Each nonblank masked display has five judgements and a mechanism tag."""
REVIEWS={
1: ("6954192e47c80776cc61da2a0e13fe4be38e1cd726e750d8cc7ae59400261a67", """
01000 rhythm 00000 unclear 11111 light 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 repeats 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 drum
00000 unclear 00000 unclear 00000 carried 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 unclear 01000 hit 00000 unclear 00000 unclear 00000 unclear 00000 repeats 00000 unclear
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00001 variables 00000 unclear 00000 unclear 00000 unclear 00000 found
00000 unclear 00000 dancers 00000 unclear 00000 unclear 00000 unclear 00000 mismatch 00000 unclear
00000 unclear 00000 unclear 00000 idle 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 10010 missing 00000 unclear 00000 unclear 00000 unclear 01000 pointed
00000 unclear 00000 unclear 00000 unclear 00000 repeats 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 fragment 00000 unclear
00000 unclear 00000 unclear 11111 drumming 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear 00000 mismatch 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 repeats 00000 unclear 00000 unclear 00000 unclear 00000 dancers
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 fragment 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear
10000 wrong 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 mismatch 00000 unclear 00000 unclear 00000 mismatch 00000 unclear 00000 unclear 00000 unclear
00000 repeats 00000 unclear 01001 drumming 00000 unclear 00000 unclear 00000 unclear 00000 mismatch
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 fragment
00000 unclear 01001 photo 00000 unclear 01000 pointed 01000 lifted 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear
"""),
}


def read(i):
    digest,flags=REVIEWS[i]
    data=flags.split()
    assert len(data)%2==0
    results=[]
    for bits,note in zip(data[::2],data[1::2],strict=True):
        assert set(bits)<={"0","1"}and len(bits)==5 and note.isalpha()
        results.append(dict(mechanism=note,**dict(zip(("need","use","applies","resolves","clear"),map(int,bits),strict=True))))
    return digest,results
