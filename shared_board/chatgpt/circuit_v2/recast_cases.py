"""RECAST. Cross wording of a rule and spacing with no changes to the final instruction."""
import sys,itertools,re
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from phrasing_cases import parts,build,deck,EVENTS,pin
from foundry_cases import OBJECTS,HELD,pattern
from switchplate_cases import labels,ANCHORS

HEAD=("classic","new")
FORMS=(
 ("and","I pressed the ~ and @.",3),
 ("after","I pressed the ~ and then @.",4),
 ("swift","I pressed the ~ and right then @.",5),
 ("delay","I pressed the ~ and a moment later @.",6),
 ("front","Then I pressed the ~ and @.",3),
 ("break","I pressed the ~. Then @.",3),
 ("breaktwo","I pressed the ~. Right then @.",4),
 ("result","I used the ~. @.",2),
 ("notice","I found that using the ~ did this. @.",4))
ARMS=("old","changed",*(name+"_"+k for k in HEAD for name,_,_ in FORMS))


def prompt(v,a):
    if a in ("old","changed"):return build(v,"0000go"if a=="old"else"1000go")
    name,key=a.split("_")
    title=("Two game switches."if key=="classic"else HELD[0])
    (s,span),=[(f,g)for n,f,g in FORMS if n==name]
    _,pair,flip,_,first=v[:5]
    def part(k):
        output=EVENTS[pair[k^flip]].result
        if ". @."in s:output=output.capitalize()
        return s.replace("~",OBJECTS[pair[k]]).replace("@",output)
    question=v[-1]["split"][1]
    return " ".join((title,part(first),part(1-first),question))


def key(v,a):
    text=prompt(v,a)
    answer=labels((text,"","story",v[6][0],()))
    words=re.findall("[a-z]+",text.lower())
    site,want,edges=answer[2:]
    pair=v[1]
    assert words[site]==v[6][0][0]and words[want]==ANCHORS[pair[v[3]]]
    gap={x-y for x,y in edges}
    assert len(gap)==1
    span,=gap
    if a not in ("old","changed"):
        assert span==dict((k,d)for k,s,d in FORMS)[a.split("_")[0]]
    assert 1<=span<=6 and len(words)<=52
    return site,want,edges,span


def verify():
    data=deck()[48:]
    for t in data:
        assert prompt(t,"notice_new")==prompt(t,"changed")
        assert prompt(t,"old")==t[-1]["act"][0]
        for a in ARMS:
            site,want,edges,d=key(t,a)
            assert "@"not in prompt(t,a)and "~"not in prompt(t,a)
            assert prompt(t,a).endswith(t[-1]["split"][1])
    def bag(t,a):return Counter(w.lower()for w in pattern.findall(prompt(t,a)))
    for a in ARMS:
        for n in range(0,len(data),4):
            for j in (n,n+1):
                assert bag(data[j],a)==bag(data[j+2],a)
    for v in data:
        for k in HEAD:
            assert bag(v,"after_"+k)==bag(v,"front_"+k)
    return pin([(v[5],v[6],v[7],[(a,prompt(v,a),key(v,a))for a in ARMS])for v in data])


if __name__=="__main__":print(verify())
