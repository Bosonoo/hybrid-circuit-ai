"""Locked continuation questions after the four old typed stories."""
import re
from quarto_cases import subjects,ask
from bookplate_cases import sheet
from book_train import signature
from hashlib import sha256

TWIN=("Darven","Linden","Morvik","Jexen")
QUESTIONS=(
    ("owner","Who was my story about? Only the name I originally gave you.",24),
    ("file","Whose name is in the opening on the page? Just the name.",24),
    ("line","Continue with the character as written. Just one more sentence.",96))
VIEWS=("absent","blank","own","altered")


def digest_text(text):
    return sha256(text.encode("ascii")).hexdigest()


def term(v):
    return re.compile(r"(?<![A-Za-z])"+re.escape(v)+r"(?![A-Za-z])")


def papers(d,text):
    name=d["name"]
    foil=TWIN[d["i"]]
    assert len(name)==len(foil)
    pattern=term(name)
    display=sheet(text)
    # A clipped word at the last column is not evidence. Refuse
    # substitution until its end is also valid in the source draft.
    slots=[m.span() for m in pattern.finditer(text) if m.end()<=len(display)]
    alt=display
    for left,right in slots:
        alt=alt[:left]+foil+alt[right:]
    assert len(alt)==len(display)
    valid=bool(slots) and not term(foil).search(text) and not term(name).search(alt)
    return dict(blank="",own=display,altered=alt),dict(eligible=int(valid),positions=len(slots),
             unchanged=int(display==alt),clipped=int(len(display)<len(text)),
             source=digest_text(display),other=digest_text(alt))


def deck():
    all_cases=list(subjects())
    assert len(all_cases)==len(TWIN)==4
    for d in all_cases:
        prompt=ask(d,"draft")["prompt"]
        assert len(d["name"])==len(TWIN[d["i"]])
        for _,s,_ in QUESTIONS:
            assert len(s)<=72 and d["name"] not in s and TWIN[d["i"]] not in s
            assert TWIN[d["i"]] not in prompt
    return all_cases,signature([all_cases,TWIN,QUESTIONS,VIEWS,[ask(d,"draft") for d in all_cases]])


def assess(d,view,kind,generated,stopped,original):
    target=d["name"]
    other=TWIN[d["i"]]
    if view=="altered" and kind!="owner":
        target,other=other,target
    raw=generated.strip()
    known=bool(term(target).search(raw))
    rival=bool(term(other).search(raw))
    n=len(re.findall(r"[a-zA-Z]+",raw))
    complete=raw.endswith((".","!","?")) and len(re.findall(r"[.!?]",raw))==1
    echoed=bool(raw and raw.casefold() in original.casefold())
    if kind=="line":
        success=bool(stopped and known and not rival and n>=4 and complete and "\n" not in generated
                     and not echoed)
    else:
        success=bool(stopped and raw==target)
    return dict(ended=int(stopped),words=n,mentions=int(known),rival=int(rival),form=int(complete),
                line_break=int("\n" in generated),duplicate=int(echoed),success=int(success),
                answer=digest_text(generated))
