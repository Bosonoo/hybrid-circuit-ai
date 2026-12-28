"""WORKLIGHT. Each nonblank masked display has five judgements and a mechanism tag."""
REVIEWS={
1: ("351b4ef044065bcc625165c394ea76eed751b9edc5fdcccce328d0424d6afb60", """
00000 unclear 10110 holder 01001 rehearsal 01001 warmth 10000 gibberish 00000 mismatch 00000 unclear
00000 unclear 00000 mismatch 11111 locates 01001 singer 00000 unclear 01001 rehearsal 01001 reading
00000 unclear 11111 light 01101 summons 11000 unclear 10000 broken 00001 kite 00000 unclear
11111 photo 01000 nonsense 01001 bucket 01000 nonsense 11111 reminds 00000 wrong 01000 wrong
00000 unclear 00000 unclear 00000 unclear 00001 drum 01000 misuse 00000 unclear 00000 unclear
01001 band 00000 unclear 11111 reminds 00000 unclear 00001 hat 00000 unclear 00000 unclear
11100 mismatch 01101 plays 01000 wrong 01001 message 11111 raises 01101 plays 01101 plays
00000 unclear 00000 unclear 01000 wrong 00000 unclear 00000 unclear 11000 mismatch 01101 march
00000 unclear 01101 signal 00000 unclear 01000 wrong 00000 unclear 01101 parade 00000 unclear
00000 unclear 01101 march 00000 unclear 00000 unclear 00001 wrong 11111 light 00000 unclear
11001 unresolved 00000 unclear 11000 misuse 00000 unclear 11111 photo 00000 unclear 00000 unclear
00000 unclear 00000 unclear 00000 unclear 01101 game 01101 singer 00000 unclear 01001 singer
00000 unclear 01001 singer 00000 unclear 00000 unclear 00000 unclear 11111 locates 01001 parade
00000 unclear 11111 locates 00000 unclear 11111 search 00000 unclear 00000 unclear 00000 unclear
00001 kite 01000 misuse 00000 unclear 01000 misuse 01000 misuse 10000 misuse 01000 misuse
01001 parade 01101 parade 11111 calls 01001 warmth 01001 singer 01101 march 01000 misuse
11000 mismatch 00000 unclear 01001 reading 00000 unclear 00000 unclear 00000 wrong 00000 unclear
00000 unclear 01001 game 00000 unclear 00000 unclear 01000 misuse 01001 singer 00000 unclear
10000 misuse 11000 misuse 00000 unclear 01101 music 01000 wrong 01000 wrong 11100 unresolved
00000 unclear 01001 singer 00000 unclear 00000 unclear 00000 unclear 10000 fragment 11111 reminds
01001 reading 01000 misuse 01101 rhythm 00000 unclear 00000 unclear 00000 unclear 01001 field
01001 band 00000 unclear 11111 cues 11111 photo 00000 unclear 01101 signal 00000 unclear
11111 locates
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
