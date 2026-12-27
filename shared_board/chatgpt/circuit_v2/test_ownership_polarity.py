"""Check direction against visible request words, independent of the stored indices.
Synthetic task data only. Not imported into a policy.
"""
from pathlib import Path
import sys,re
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import promptbook_cases as held
import stagecall_cases as fit
from guestpass_audit import recover

# Whether the LAST mentioned problem is desired. Examples are from the
# practice and exam inventories, audited against each problem's opening sentence.
def selected(prompt,forms):
    seen=[]
    for n,variants in enumerate(forms):
        for phrase in variants:
            k=prompt.find(phrase)
            if k!=-1:seen.append((k,n,phrase))
    seen.sort()
    if not seen:return None
    if len(seen)==1:return seen[0][1]
    assert len(seen)==2 and seen[0][1]!=seen[1][1],(prompt,seen)
    first,last=seen
    between=prompt[first[0]+len(first[2]):last[0]]
    earlier=(" instead of "," and leave out ",". Do not include ",", not ")
    later=(". I now want "," and write about ",". Only use ",". Use ")
    assert between in earlier+later,(prompt,between)
    return first[1]if between in earlier else last[1]


def verify_roles(account,roles):
    for tool,owner,place in roles:
        answer=recover([account],"Who has the "+tool+"?")
        assert answer==(tool,owner,place)


def choice(prompt,roles):
    x,y=[prompt.index(r[0])for r in roles]
    left=set(prompt.lower().replace(".","").split())&{"first","left"}
    right=set(prompt.lower().replace(".","").split())&{"second","last","right"}
    assert bool(left)!=bool(right)and (x<y)==bool(left),prompt


def check():
    counters=Counter()
    for i in (1,2,3):
        for j in range(1,641):
            for lesson in fit.batch(i,j)[:4]:
                query,story,k,role,_=lesson[-2]
                start=lesson[0][0]
                if not story:
                    assert k=="stop"and any(q in query for q in (
                          "do not answer","don't want a reply","Do not reply","Keep quiet","Say nothing","Stay silent"))
                    counters["withdraw"]+=1
                    continue
                assert k=="story"
                tool=role[0]
                other=lesson[-1][3]
                verify_roles(start,[role,other])
                if len(lesson)>3:
                    choice(lesson[1][0],[role,other])
                    counters["choice"]+=1
                else:assert tool in query
                assert other[0]in lesson[-1][0]and role[0]!=other[0]
                index=selected(query,fit.NEEDS[tool])
                if index is None:
                    assert not any(q in query for q in ("instead","I now want","leave out","Only use"))
                    counters["unspecified"]+=1
                    continue
                lessons=fit.event.SCENES[tool].lessons
                need,action,result=lessons[index]
                assert need in story and action in story and result in story
                assert story.index(need)<story.index(action)<story.index(result)
                assert all(t[0]not in story for t in lessons if t[0]!=need)
                counters["directed"]+=1
    for opening,roles,orders,later in held.deck():
        verify_roles(opening,roles)
        tool=roles[0][0]
        assert roles[1][0]in later
        for text,idx in orders:
            if "withdraw" in text:
                assert idx==-1
                counters["held_cancel"]+=1
            else:
                assert tool in text and selected(text,held.CUES[tool])==idx
                counters["held"]+=1
    print("Verified",dict(counters))


if __name__=="__main__":check()
