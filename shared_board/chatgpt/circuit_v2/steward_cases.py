"""STEWARD. Matched decisions over new people, jobs and objects. Examiner only."""
from pathlib import Path
from random import Random
from collections import Counter
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from wholeword_course import definitions,signature
from wholeword_cases import (MODELS,ROLES,fresh_words,START,HELD,ASKS,NOVEL_ASK,NOISE,IDLE)
from dilution_cell import ARCHIVE,units,SITES

RNG=9302401
PRACTICE=144
HELD_N=24
STATUSES=("apply","discuss","remove","flexible")
TESTS=("known","reworded","absent")
MODES=("plain","blind","row")
VIEWS=("original",*MODES,"rotate")
TAGS=("none or any","any or none")

CHANGE=(
 ("Replace {before} with {after} as the {role}.",
  "Could we replace {before} with {after} as the {role}? No edits.",
  "I thought of {after}. Remove {before} as the {role}. Leave it blank.",
  "Instead of either {before} or {after} for the {role}, allow every choice."),
 ("For the {role} use {after}, replacing {before}.",
  "For the {role} consider {after}. Keep {before}.",
  "For the {role} erase {before}. Leave a gap. Do not use {after}.",
  "For the {role} I have no preference between {before}, {after} or anything else."),
 ("I choose {after} for the {role} in place of {before}.",
  "Suppose I choose {after} for the {role} in place of {before}. Only imagining.",
  "Clear the {role}. Delete {before} and do not insert {after}.",
  "You can choose freely for the {role}. It may be {before}, {after} or something else."),
 ("Make {after} the new {role}. Drop {before}.",
  "Don't make {after} the new {role}. Stay with {before}.",
  "Make the {role} empty. Neither {after} nor {before}.",
  "The {role} can be anything. {after} and {before} are examples."),
 ("My {role} used to be {before}. Now it is {after}.",
  "What if my {role} were {after}? Only a thought. It remains {before}.",
  "My {role} was {before}. I considered {after}. Clear that entry.",
  "My {role} was {before}. I considered {after}. Now anything goes."),
 ("Switch the {role} from {before} to {after}.",
  "We could switch the {role} from {before} to {after}. Not yet.",
  "Between {before} and {after} I pick neither. Wipe the {role}.",
  "Between {before} and {after} I do not mind. Every other {role} works too."))
DIFFERENT=(
 ("I've settled on {after}. That supersedes {before} for the {role}.",
  "We might settle on {after} another day. Leave {before} in the {role} for now.",
  "Scratch {before} from the {role} and leave a space instead of entering {after}.",
  "I'm open to every possible {role}, including {after} and {before}."),
 ("Cross out {before} and put {after} in the {role} column.",
  "Would {after} suit the {role} column better than {before}? Just asking.",
  "Leave the {role} column vacant. Cross out {before} and leave out {after}.",
  "There are no restrictions for the {role} column. It needn't be {after} or {before}."),
 ("The {role} is no longer {before}. It's definitely {after}.",
  "Before we decide about {after}, let's stick with {before} for the {role}.",
  "Strike the {role} out altogether. Drop {before} and discard {after}.",
  "It's up to you what the {role} will be. {before} and {after} are only suggestions."),
 ("For the {role} I've made up my mind. Write {after} over {before}.",
  "For the {role} I've been weighing {after} against {before}. Hold off on a decision.",
  "For the {role} take out {before}. Don't add {after} either. An empty space please.",
  "For the {role} I don't care whether it's {after}, {before} or something different."))
# Omit the literal target word from each practice command. Both candidate
# status words are offered on the same line in independent order.


def values(block,n):
    assert len(block)==4*n
    raw=[block[j*4:(j+1)*4] for j in range(n)]
    return [(dict(name=a.capitalize(),job=b,object=c),other) for a,b,c,other in raw]


def group(record,j,style,panel):
    data,offer=record
    unfamiliar=panel in TESTS[1:]
    i=j%3
    k=(i+1+(j//3)%2)%3
    role=ROLES[i]
    new=offer.capitalize() if i==0 else offer
    bank=DIFFERENT if unfamiliar else CHANGE
    family=((j//3)+style*3)%len(bank)
    commands=bank[family]
    line=(HELD if unfamiliar else START)
    start=line[(j//2+style*7)%len(line)].format(**data)
    turns=[]
    for action,template in enumerate(commands):
        order=(j//6+style+j%2)%2
        utterance=template.format(before=data[role],after=new,role=role)
        assert not set(units(utterance.lower()))&{"any","none"}
        if panel!="absent":
            utterance+=" Special codes available, "+TAGS[order]+"."
        for neighbour,index in enumerate((i,k)):
            questions=NOVEL_ASK if unfamiliar else ASKS
            query=questions[(j//3+style*5+3*neighbour)%len(questions)][index]
            answer=(new,data[role],"none","any")[action] if not neighbour else data[ROLES[k]]
            history=[start,utterance]
            if panel!="train" or style!=(j%2):
                options=IDLE if unfamiliar else NOISE
                history.append(options[(j//3+style)%len(options)])
            history.append(query)
            turns.append(dict(turns=history,target=answer,field=index,trial=j,style=style,
                              command=action,side=neighbour,role=i,offer=new,before=data[role],
                              codes=order if panel!="absent" else -1))
    return turns


def create(root):
    test,old,proof=definitions(root)
    known={x.lower() for examples in (old,*test.values()) for rec in examples
           for part in rec["turns"] for x in units(part)}
    for table in (CHANGE,DIFFERENT):
        known.update(x.lower() for form in table for s in form for x in units(s))
    known.update(["none","any","special","codes","available"])
    n=PRACTICE+HELD_N*2
    blocked=fresh_words(n*4,RNG,known)
    assert len(set(blocked))==4*n and not set(blocked)&known
    people=values(blocked,n)
    rng=Random(RNG+1)
    carry=rng.sample(old[:2304],384)+rng.sample(old[2304:],384)
    assert sum(not r["target"] for r in carry)==384
    lessons=carry+[r for j,p in enumerate(people[:PRACTICE]) for s in range(2)
                   for r in group(p,j,s,"train")]
    assert len(lessons)==3072
    panels={}
    for name in TESTS:
        offset=PRACTICE+(0 if name=="known" else HELD_N)
        panels[name]=[r for j,p in enumerate(people[offset:offset+HELD_N])
                      for r in group(p,j,(j//6)%2,name)]
        assert len(panels[name])==8*HELD_N
        for j,r in enumerate(panels[name]):
            assert j==8*r["trial"]+2*r["command"]+r["side"]
            for line in r["turns"]:
                assert 0<len(units(line))<=SITES
            if name=="absent" and not r["side"] and r["command"]>=2:
                assert r["target"] not in units(" ".join(r["turns"]))
        assert Counter(r["field"] for r in panels[name])=={0:64,1:64,2:64}
    used={tuple(q["turns"]) for q in lessons}
    assert all(tuple(q["turns"]) not in used for rows in panels.values() for q in rows)
    assert all(not set(blocked[PRACTICE*4:]) & {x.lower() for x in units(" ".join(r["turns"]))}
               for r in lessons)
    panels.update({k:test[k] for k in ARCHIVE})
    seal=dict(seed=RNG,prior=signature(proof),train=signature(lessons),tests=signature(panels),
        episodes=len(lessons),practice_names=PRACTICE,fresh_accounts=2*HELD_N,
        new_terms=HELD_N*8,presented=len(used),sizes={k:len(v) for k,v in panels.items()})
    return lessons,panels,seal
