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
2: ("e5046299d37c26033605654aa59420629208ea61901c3364262e2df2e7e3b79e", """
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 substitute 00000 unclear
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 bucket 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear 01001 bird 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 garbled 00000 unclear 00000 unclear
00000 unclear 00000 dance 01000 marking 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 01100 timing
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 holding
01001 dance 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00001 dance 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear
11111 timing 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 repeats 00001 unrelated 00001 location 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 10000 fragment 00000 unclear
00000 unclear 00000 unclear 00000 unclear 00001 location 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 01000 marking 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear
01100 timing 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear 11111 photo 00000 unclear 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear 00000 unclear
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
