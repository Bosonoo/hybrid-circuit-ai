"""Frozen name tests. Explicit one-word requests, no completions provided."""
from pathlib import Path
from random import Random
from hashlib import sha256
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_practice import PEOPLE
from book_request import NAMES


def groups():
    r=Random(923411)
    known=r.sample([s for s in PEOPLE if len(s)>2 and s not in NAMES],64)
    used=set(known)
    for j,x in enumerate(known):
        while True:
            root=r.choice("Br Sk Sn Pl Fr Kr Gr Ve De Fl Wr Th Ch Sl Qu Bl Pr".split())+r.choice("an en in un or ar il om ub ib".split())+"v"
            p,q=r.sample(["a","e","i","o","y"],2)
            y,z=root+p,root+q
            if not {y,z}&used:
                used.update((y,z))
                break
        yield j,x,y,z


def cases():
    for j,x,y,z in groups():
        thing=["bike","plane","sled","van"][j%4]
        who=["visitor","actor","passenger","guide"][(j//4)%4]
        def single(a):
            return [f"I call the {thing} {a}. Repeat just that name.",
                    f"Here is {a} the {thing}. In a single word, what is its name?",
                    f"The {thing}'s name is {a}. Give me that name alone.",
                    f"Please echo the name of this {thing} called {a}. Just the name."][(j//8)%4]
        def pair(a,b,role):
            return f"I call the {thing} {a} and the {who} {b}. Say just the name of the {role}."
        yield "familiar",j,single(x),x,None
        yield "new",j,single(y),y,None
        yield "first",j,pair(y,z,thing),y,z
        yield "second",j,pair(y,z,who),z,y
        yield "reversed",j,pair(z,y,thing if j%2 else who),z if j%2 else y,y if j%2 else z


def prepare(alphabet):
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(alphabet))
    questions=[[[v+8 for v in codec.encode(q).ids]] for _,_,q,_,_ in cases()]
    assert len(questions)==len({json.dumps(q) for q in questions})==320
    return dict(questions=questions,alphabet=sha256(alphabet.read_bytes()).hexdigest())


def check_overlap(root):
    """Verify exact strings in the transfer corpus. No claim about earlier pretraining."""
    from tokenizers import Tokenizer
    from book_stream import read,CODE
    from book_pack import ALPHABET
    import re
    from collections import Counter
    codec=Tokenizer.from_file(str(root/"alphabet.json"))
    words=Counter()
    space=codec.encode(" ").ids[0]
    for k in ("discuss","chapters","practice"):
        data,_=read(root,k+"_000",ALPHABET)
        for start in range(0,len(data),50000):
            # Read with overlap, count a complete word only within each window.
            # The overlap can count some words twice. Only presence matters.
            ids=(data[max(0,start-100):start+50100]&CODE).astype(int)
            text=codec.decode([(i-8 if i>=8 else space) for i in ids.tolist()])
            words.update(re.findall(r"\b[A-Za-z]+\b",text))
    fresh=[k for _,_,y,z in groups() for k in (y,z)]
    print("practice names",sum(words[x]>0 for _,x,_,_ in groups()),"new in transfer",sum(words[x]>0 for x in fresh))
    assert all(words[x]>0 and words[y]==words[z]==0 for _,x,y,z in groups())


if __name__=="__main__":
    from books_data import ROOT
    check_overlap(ROOT)
    body=json.dumps(prepare(ROOT/"alphabet.json"),separators=(",",":")).encode()
    with (ROOT.parent/"spell.json").open("xb") as f:
        f.write(body)
    print(sha256(body).hexdigest(),len(body))
