"""CASTLIST. Mechanical word counts in already generated stories. Never an input."""
import re

WORD=re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
CAP=re.compile(r"[A-Z][a-z]+")
BOUNDARY=re.compile(r"[.?!\n]")
CUTS=(32,300,900)


def scan(text,initial,allowed):
    """One-based word positions. Any punctuation in BOUNDARY opens a new sentence."""
    end=0
    hits=[]
    n=0
    for n,m in enumerate(WORD.finditer(text),1):
        w=m.group()
        boundary=(n==1 or bool(BOUNDARY.search(text[end:m.start()])))
        end=m.end()
        if n<=32 or not CAP.fullmatch(w):
            continue
        group="same" if w==initial else "list" if w in allowed else "other"
        hits.append((group,n,int(not boundary)))
    return n,hits


def counts(n,hits):
    out=dict(words=n)
    for group in ("same","list","other"):
        sites=[(pos,mid) for g,pos,mid in hits if g==group]
        out[group+"_first"]=min((p for p,_ in sites),default=0)
        out[group+"_inside"]=min((p for p,m in sites if m),default=0)
        out[group+"_end"]=sum(int(4*p>3*n) for p,_ in sites)
        for cut in CUTS:
            out[group+str(cut)]=sum(p>cut for p,_ in sites)
            out[group+"_in"+str(cut)]=sum(p>cut and m==1 for p,m in sites)
    assert len(hits)==sum(out[k+"32"] for k in ("same","list","other"))
    return out


def classify(name,other,text,allowed,answer):
    valid=int(bool(name))
    distinct=int(bool(valid and other and name!=other))
    n,hits=scan(text,name,allowed)
    y=counts(n,hits)
    rival=int(bool(distinct and y["list32"]))
    inside=int(bool(distinct and y["list_in32"]))
    return dict(**y,valid=valid,distinct=distinct,after=answer,
                list_start=rival,inside_start=inside,both=int(bool(rival and y["same32"])),
                list_recall=rival*answer,inside_recall=inside*answer,
                own_start=int(bool(y["same32"])),own_end=int(bool(y["same_end"])),
                missed_inside=int(bool(inside and not answer)),
                different_end=int(bool(distinct and y["list_end"])))
