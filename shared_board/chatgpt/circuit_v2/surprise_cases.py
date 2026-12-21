"""SURPRISE. Hold identity and layout still, vary the source of an object."""
from hashlib import sha256
from random import Random
from pathlib import Path
from tokenizers import Tokenizer
import re
from notepad_cases import fresh,sig
from coda_cases import OBJECTS,ALPHABET,START

SALT=35632931
SIZE=16
RESERVE=8
VARIANTS=("open","named","cancel")
DECODERS=("greedy","sample0","sample1")
FORMS=(
    "Start a tale about {n} finding {s}.",
    "Tell how {n} found {s}. One opening line.",
    "Write the opening. Our hero {n} found {s}.",
    "Begin a tale where {n} discovers {s}.",
    "Open the story with {n} finding {s}.",
    "Start by telling how {n} came across {s}.",
    "Write a first sentence where {n} found {s}.",
    "Can you start a tale? {n} just found {s}.")
CANCEL=("Don't write anything yet.","Never mind. Don't start.","Please wait. No story.",
        "Hold off on the opening.","Just wait. No writing.","No story yet. Hold on.",
        "Stop. No opening for now.","Cancel that. No story please.")


def streams(seed,index):
    # No hidden dependence on the lesson, answer, object or model family.
    return [SALT+10303*seed+41*index+j for j in range(2)]


def item(n,index,k):
    v=index%4+4*(index>=SIZE)
    def message(piece):
        return FORMS[v].format(n=n,s=piece)
    r=dict(index=2*index,salt=SALT,hero=n,form=v,asked=k,open=message("something"),
           named=message("a "+OBJECTS[k]),cancel=CANCEL[v])
    assert all(len(r[x])<=72 for x in VARIANTS)
    assert r["open"].replace("something","a "+OBJECTS[k])==r["named"]
    assert not set(re.findall("[a-z]+",r["open"].lower()))&set(OBJECTS)
    assert all(r["named"]!=s.format(n=n,obj=OBJECTS[k]) for group in START for s in group)
    return r


def cases(h):
    p=Path(h)/"v2books"/"edition1"/"alphabet.json"
    assert sha256(p.read_bytes()).hexdigest()==ALPHABET
    port=Tokenizer.from_file(str(p))
    # Names assigned to CODA are sampled from indices 25000 through 44999.
    raw=fresh(174000)
    bank=[]
    for s in raw[171000:]:
        n=s.capitalize()
        if len(port.encode(n).ids)!=3:
            continue
        targets=[n+" found the "+obj+"." for obj in OBJECTS]
        if any(len(port.encode(y).ids)>11 for y in targets):
            continue
        bank.append(n)
        if len(bank)==SIZE+RESERVE:
            break
    assert len(set(bank))==SIZE+RESERVE
    assert not set(x.lower() for x in bank)&set(raw[:45000])
    g=Random(SALT)
    order=g.sample(range(4),4)
    # Every form sees every named object once on the main panel.
    rows=[item(n,j,order[(j%4+j//4)%4]) for j,n in enumerate(bank)]
    proof=dict(exam=sig(rows),alphabet=ALPHABET,forms=sig(FORMS),cancel=sig(CANCEL),
               rng=sig([streams(i,j) for i in (1,2,3) for j in range(len(rows))]))
    return rows,proof


def grade(hero,text,ended):
    prefix=hero+" found the "
    match=re.fullmatch(re.escape(prefix)+"([A-Za-z]+)[.]",text)
    noun=match.group(1) if match else ""
    k=OBJECTS.index(noun) if noun in OBJECTS else -1
    return dict(ended=int(ended),exact=int(ended and k>=0),item=k if ended else -1,
                other=int(bool(ended and match and k<0)),prefix=int(text.startswith(prefix)),
                name=int(bool(re.match(re.escape(hero)+r"(?![A-Za-z])",text))),
                length=len(text),answer=sig(text))
