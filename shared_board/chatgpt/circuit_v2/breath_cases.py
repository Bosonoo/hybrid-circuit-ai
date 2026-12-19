"""Paired length questions and fixed continuations for the BREATH diagnostic.

Only digests and aggregate statistics are public. No held prose is practice.
"""
import hashlib
import json
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from vellum_cases import tests

STAGES=(30,90,210,500,900,1250)
PANELS=("plain","reversal","mismatch")
N=12
FROZEN="6b1525942c2c10c34da322b83f153cf53c26d543dbc957132940090af64395a1"


def messages(name,thing,i):
    a,b,*_=list(tests())[i]
    item=f"{name} and the {thing}"
    p="Please write a {} story about "+item+"."
    q="Tell me a {} story about "+item+". I don't want a {} one."
    return [p.format("long"),p.format("short"),q.format("long","short"),
            q.format("short","long"),a,b]


def cut(text):
    words=list(re.finditer(r"\S+",text))
    out=[]
    for n in STAGES:
        start=max(n,1+(out[-1][1] if out else 0))
        for j in range(start-1,min(n+90,len(words)-1)):
            word=words[j]
            m=re.search(r"""[a-z]{2}([.!?]["'’”]?)$""",word[0])
            if m and re.match(r"""["'‘“]?[A-Z]""",words[j+1][0]):
                out.append((n,j+1,word.start()+m.start(1),word.end()))
                break
        else:
            return None
    return out


def contacts(text,codec):
    ends=cut(text)
    if not ends:
        return None
    out=codec.encode(text)
    bychar={b:j for j,(_,b) in enumerate(out.offsets)}
    if any(a not in bychar or b not in bychar for _,_,a,b in ends):
        return None
    taps=[]
    for n,w,a,b in ends:
        u,v=bychar[a],bychar[b]
        if u>=v:
            return None
        taps.extend(((n,w,"word",u),(n,w,"stop",v)))
    sample=[k+8 for k in out.ids[:taps[-1][-1]+1]]
    if codec.decode([k-8 for k in sample])!=text[:ends[-1][-1]]:
        return None
    return sample,taps


def cases():
    from book_shelves import chapters,SHELVES
    from tokenizers import Tokenizer
    import release
    codec=Tokenizer.from_file(str(release.HOME/"v2books"/"edition1"/"alphabet.json"))
    practice={c["author"] for c in chapters(SHELVES)}
    people=set()
    for x in sorted(chapters(SHELVES,True),key=lambda c:c["mark"]):
        assert x["author"] not in practice
        if x["author"] in people or not x["held"]:
            continue
        found=contacts(x["text"],codec)
        if not found:
            continue
        prompts=messages(x["names"][0],x["nouns"][0],len(people))
        people.add(x["author"])
        yield x["mark"],x["author"],prompts,*found
        if len(people)==N:
            return
    raise ValueError("insufficient distinct held authors")


def mark(rows):
    return hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest()


if __name__=="__main__":
    rows=list(cases())
    print(mark(rows),len(rows),[len(x[3]) for x in rows])
    assert mark(rows)==FROZEN
