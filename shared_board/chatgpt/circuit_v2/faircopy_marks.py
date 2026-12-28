"""Masked reader. One row per unique request, expected facts and unedited delivery."""
REVIEWS={
1: ("92a180419320f2f11c14ecb242e0857062bed950fa1da71e129bb3147fa5aa93", """
11000 mismatch 11111 resolves 00000 fragment 11111 locates 01000 garbled 11111 retrieves 11111 reassures
11111 prompts 11000 wrongsubject 11111 synchronises 11111 reassures 11111 locates 11111 shades 11111 reassures
11111 reunites 11111 records 11111 guides
"""),
}


def read(i):
    digest,flags=REVIEWS[i]
    data=flags.split()
    assert len(data)%2==0
    results=[]
    for bits,note in zip(data[::2],data[1::2],strict=True):
        assert set(bits)<={"0","1"}and len(bits)==5 and note.isalpha()
        results.append(dict(reason=note,**dict(zip(("need","use","applies","resolves","clear"),map(int,bits),strict=True))))
    return digest,results
