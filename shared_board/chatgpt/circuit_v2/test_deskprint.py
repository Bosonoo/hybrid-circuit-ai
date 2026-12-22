"""Exact matches require an unbroken turn. Verify with a separate exhaustive search."""
from pathlib import Path
import sys
import random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import deskprint as d


def brute(query,turns,internal=False):
    n=len(query)
    spans=[]
    for j in range(n):
        length=0
        for text in turns:
            for s in range(len(text)):
                w=0
                while j+w<n and s+w<len(text) and (not internal or s+w<j) and query[j+w]==text[s+w]:
                    w+=1
                if w>=8:
                    length=max(w,length)
        spans.append(length)
    return spans


def check():
    g=random.Random(1959)
    for i in range(24):
        subject=g.choices("wxyz",k=42) if i%3 else ["w"]*42
        a=subject[2:10]+["q"]+subject[10:26]
        b=subject[21:33]+subject[7:15]
        docs=[a,b]
        exact=brute(subject,docs)
        assert d.lp.spans({"x":subject},iter(docs))[0]["x"]==exact
        assert d.recover(d.positions(exact),len(subject))==exact
        assert d.self_match(subject)==brute(subject,[subject],True)
        covered={j for u,length in enumerate(exact) for j in range(u,u+length)}
        assert d.stats(exact)["match8"]==len(covered)
    assert not any(d.lp.spans({"x":list("abcdefgh")},[list("abcd"),list("efgh")])[0]["x"])
    assert d.stats([31]+[0]*1199)["qualified"] and not d.stats([32]+[0]*1199)["qualified"]
    print("DESKPRINT exact lengths, word union, self repetitions and turn boundaries OK")


if __name__=="__main__":
    check()
