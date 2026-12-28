"""Masked reader. One row per unique request, expected facts and unedited delivery."""
REVIEWS={
1: ("92a180419320f2f11c14ecb242e0857062bed950fa1da71e129bb3147fa5aa93", """
11000 mismatch 11111 resolves 00000 fragment 11111 locates 01000 garbled 11111 retrieves 11111 reassures
11111 prompts 11000 wrongsubject 11111 synchronises 11111 reassures 11111 locates 11111 shades 11111 reassures
11111 reunites 11111 records 11111 guides
"""),
2: ("7ec34ca5637dfa1298b8a27c126bbb514696885250fbcb12d4cf9b5a9e13c897", """
11111 reunites 11000 wrongsubject 11111 conveys 11111 locates 01000 garbled 01000 garbled 11111 records
11111 shades 11100 wind 11111 synchronises 10001 unclear 11111 locates 11111 retrieves 11111 prompts
11111 reminds 11111 prompts
"""),
3: ("2a3b739be892de7690032b15e38eaa0a1469abbcb7f4e2eb6c174a25a404668c", """
11111 locates 11111 entertains 00000 fragment 11111 retrieves 01001 noneed 11111 shades 10001 wrongholder
11111 reassures 11111 reunites 11111 lights 11000 mismatch 11111 locates 11111 reassures 11111 signals
11101 noresult 11111 records 11111 carries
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
