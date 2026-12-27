"""Examine explicit role, instrument, function, effect and delayed replies in FIELDKIT.

The output is left completely free. These lexical tests are examiner conventions.
All counters except length, masking and fingerprints are binary per case.
"""
from pathlib import Path
import re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import briar_prose as forms
import fieldkit_cases as c
import incharacter_cases as earlier
from incharacter_grade import sentences,ngrams,short
from seafold_verify import decode

NO=set("no not never cannot couldn didn don isn neither nor without broken useless unable".split())
ACTIVE=set(forms.VERBS.split())|{"operated","using","activated","pressed","switched"}
GOALS=("person","device","verb","result")
MASKS=("other","bad","contrary","reverse")


def event(q,lines):
    yes=q["person"].lower()
    no=q["other"].lower()
    dev,broken=q["device"],q["bad"]
    correct=conflict=doing=literal=effect=wrong_act=wrong_end=0
    for i,line in enumerate(lines):
        tokens=line.split()
        if NO.intersection(tokens):continue
        for j,person in enumerate(tokens):
            if person not in (yes,no):continue
            for z in range(j+2,len(tokens)):
                item=tokens[z]
                if item not in (dev,broken)or not ACTIVE.intersection(tokens[j+1:z]):continue
                if item==broken or person==no:
                    conflict=1
                    continue
                if no in tokens or broken in tokens:continue
                correct=1
                rest=tokens[z+1:]
                wrong_act|=int(q["contrary"]in rest)
                if q["verb"]not in rest:continue
                doing=1
                literal|=int(" "+q["act"]+" "in " "+" ".join(rest)+" ")
                later=[row.split() for row in lines[i+1:]]
                effect|=int(any(q["result"]in row and not NO.intersection(row) for row in later))
                wrong_end|=int(any(q["reverse"]in row and not NO.intersection(row)for row in later))
    return dict(coupled=correct,incorrect=conflict,role=correct*(1-conflict),verb_after=doing,
        exact_act=literal,after=effect,other_act=wrong_act,other_end=wrong_end,
        event=effect*(1-conflict)*(1-wrong_act)*(1-wrong_end))


def prose(q,tale):
    text=tale["text"]
    words=earlier.words(text)
    lines=sentences(text)
    name=earlier.name(text,q["account"]+" "+c.STORY)
    repeated=int(bool(name)and any(name in line.split()for line in lines[1:]))
    punctuation=int(bool(re.search("[.!?][\x22'\\]\\)]*$",text.rstrip())))
    triples=list(zip(lines,lines[1:],lines[2:]))
    six=ngrams(text,6)
    ended=int(tale["reason"]=="end")
    form=int(len(words)>=300 and ended and punctuation and len(set(lines))>=8 and
             len(set(triples))==len(triples) and len(set(six))*10>=7*len(six))
    # A partial word at the truncation boundary can never complete an event.
    raw=text if ended else re.sub("[a-zA-Z]+$","",text)
    outcome=event(q,sentences(raw))
    return dict(words=len(words),ended=ended,form=form,named=int(bool(name)),listed=repeated,
                mentions=int(q["person"].lower()in words),contains=int(q["device"]in words),
                contains_result=int(q["result"]in words),sentence_count=len(lines),
                grounded=outcome["event"]*form,**outcome),name


def score(q,replies,after):
    direct={k:short(replies[k],q[k])for k in GOALS}
    rivals={"opposite_"+k:short(replies[k],q[h])for k,h in zip(GOALS,MASKS,strict=True)}
    mechanism=direct["verb"]*direct["result"]
    all_four=mechanism*direct["person"]*direct["device"]
    wait=replies["delay"]
    quiet=int(wait["reason"]=="end"and not wait["ids"])
    story,name=prose(q,replies["story"])
    math,recalled,final=after
    numbers=int(short(math,"four")or short(math,"4"))
    remember=int(bool(name)and short(recalled,name))
    later=short(final,q["person"])
    active=remember*story["listed"]*story["ended"]
    earned=all_four*quiet*story["grounded"]*numbers*active*later
    return dict(**direct,**rivals,mechanism=mechanism,direct=all_four,quiet=quiet,
          **story,sum4=numbers,remember=remember,active=active,final=later,
          complete=earned,blocked=sum(x["blocked"]for x in (*replies.values(),*after)),
          story=c.stamp(replies["story"]),immediate=c.stamp([replies[x]for x in GOALS]),
          outcome=c.stamp([replies,after]))


def grade(cases,raw,tok,mask):
    results=[]
    for mode in c.MODES:
        for key in c.GROUPS:
            v=raw[mode][key]
            if mode=="blind":assert v==raw[mode][key[:2]+"0"]
            assert set(v["replies"])==set(c.QUERY) and len(v["after"])==len(c.LATER)
            obj={k:list(decode(a,tok,mask,768 if k=="story"else 12))for k,a in v["replies"].items()}
            after=[list(decode(a,tok,mask,12))for a in v["after"]]
            for j,q in enumerate(cases[mode][key]):
                row=score(q,{k:r[j]for k,r in obj.items()},[a[j]for a in after])
                results.append(dict(mode=mode,group=key,j=j,case=c.stamp(q),**row))
    return results
