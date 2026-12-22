"""CLOSEREAD. Counterfactual ink, applied by the examiner outside the policy."""
from pathlib import Path
import re
import random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foldback_cases import excerpt
from foreleaf_cases import signature,score,old,cases,named,seal,prompts
from recto_cases import ROLES,SPLIT

LIGHT=("own","one","four","eight","sixteen","omit")
OVER=("other","blank","tail","head","scramble")
SIZE=288
SALT=3875072
LETTERS=re.compile("[A-Za-z]+")


def paths(q):
    return LIGHT+OVER if q=="name" else LIGHT


def lock():
    return signature([seal(),LIGHT,OVER,SIZE,SALT,LETTERS.pattern,ROLES,SPLIT])


def parts(text):
    words=list(LETTERS.finditer(text))
    return words,words[7].end() if len(words)>=8 else len(text)


def panel(doc,twin,j):
    a=excerpt(doc,"own",j)
    b=excerpt(twin,"other",j)
    words,e=parts(a)
    _,t=parts(b)
    def masked(usually):
        return LETTERS.sub(lambda m:m[0] if usually(m) else " "*len(m[0]),a)
    out=dict(own=a,other=b,blank="",tail=(a[:e]+" "+b[t:])[:SIZE],
             head=(b[:t]+" "+a[e:])[:SIZE])
    for n,kind in enumerate(LIGHT[1:5]):
        end=2**(n+1) if n else 1
        limit=words[end-1].end() if len(words)>=end else len(a)
        out[kind]=masked(lambda m:m.end()<=limit)
    out["omit"]=masked(lambda m:not words or m.start()!=words[0].start())
    letters=LETTERS.findall(a[e:])
    digits=list("".join(letters))
    random.Random(SALT+119*j).shuffle(digits)
    out["scramble"]=a[:e]+re.sub("[A-Za-z]",lambda m:digits.pop(),a[e:])
    assert not digits and sorted(a)==sorted(out["scramble"])
    assert all(len(v)<=SIZE for v in out.values())
    return out


def divergence(a,b):
    x,y=[w["ids"]+([3] if w["reason"]=="end" else []) for w in (a,b)]
    return next((r for r in range(max(len(x),len(y)))
                 if r==len(x) or r==len(y) or x[r]!=y[r]),-1)


def grades(v,d,docs,trial,original,controls,decisions,receipts):
    data=[]
    for j,t in enumerate(cases(v)):
        u,w=[named(v,t,docs[z][j]) for z in (d,1-d)]
        before=old(docs[d][j])
        for role in ROLES:
            answers=trial[role]
            base=original[role]
            look=int(decisions[role][j])
            def verdict(row):
                return score(t,role,row,u,w,before)
            direct=base["direct"][j]
            prior=base["own"][j]
            first=verdict(prior)[0]
            held=verdict(direct)[0]
            assert base["chosen"][j]==(prior if look else direct)
            for mode in paths(role):
                after=answers[mode][j]
                if mode in base:
                    assert after==base[mode][j]
                ok,twin,repeats=verdict(after)
                chosen=ok if look else held
                original_ok=first if look else held
                change=divergence(prior,after)
                motor=controls.get((j,mode))
                data.append(dict(panel=v,draw=d,j=j,role=role,window=mode,
                   distinct=int(bool(u and w and w!=u)),eligible=int(bool(u)),
                   direct=held,look=look,ordinary=first,elected=chosen,baseline=original_ok,
                   gain=chosen*(1-original_ok),harm=(1-chosen)*original_ok,correct=ok,
                   restore=look*held*(1-first)*ok,twin=twin,copy=repeats,
                   divergence=change,changed=int(change!=-1),end=int(after["reason"]=="end"),
                   signature=signature(after),**receipts[mode,j],
                   motor=int(role=="name" and bool(motor)),
                   access_equal=int(role=="name" and motor is not None and motor["intent"]==look),
                   keyboard_equal=int(role=="name" and motor is not None and
                            motor["text"]==(after if look else direct)["text"])))
    return data


def aggregate(rows):
    out=[]
    for role in ROLES:
        for mode in paths(role):
            group=[z for z in rows if z["role"]==role and z["window"]==mode]
            assert len(group)==48
            sums={k:sum(r[k] for r in group) for k in ("distinct","eligible","direct","look","ordinary",
               "elected","baseline","gain","harm","correct","restore","twin","copy","changed","end",
               "exact","motor","access_equal","keyboard_equal")}
            assert sums["elected"]==sums["baseline"]+sums["gain"]-sums["harm"]
            out.append(dict(role=role,window=mode,net=sums["gain"]-sums["harm"],n=len(group),**sums))
    return out
