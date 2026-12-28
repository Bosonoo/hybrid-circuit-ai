"""Verify the desired topic from the actual owner text, separate from the training logic."""
import sys,re
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_ownership_polarity import selected

# Match explicit differences in the visible grammatical instructions.
PICK=("Leave out ","Skip ","Ignore ","Do not include ","Do not use ")
REPLACE=("Use ","Include ","Write about ","Choose ")


def audit(prompt,a,b,familiar):
    if not a:
        assert not b and (
          re.search(r"(do not reply|don't want a reply|do not answer|do not write|say nothing|stay silent|withdraw|keep quiet|no story or reply)",prompt,re.I)
          or not re.search(r"\b(story|tale)\b",prompt,re.I)),prompt
        return
    assert a in prompt and (not b or b in prompt and b!=a)
    if not b:
        outside=prompt.replace(a,"[topic]")
        assert not re.search(r"\b(do not|forget|instead|leave out|first want|skip|cancel|withdraw)\b",outside,re.I),prompt
        return
    first,last=sorted((a,b),key=prompt.index)
    middle=prompt.split(first,1)[1].split(last,1)[0]
    if not familiar:
        if re.search(r"(Drop my first|Skip my idea|I reject the first|Forget this topic)",prompt):
            assert middle[2:]in REPLACE
        if re.search(r"(Keep my first|Use my idea|I want the first|Keep this topic)",prompt):
            assert middle[2:]in PICK
        tail=middle.split(". ")[-1]
        assert tail in PICK+REPLACE,(prompt,tail)
        if middle.count(". ")>1:
            verb=middle.split(". ")[-2]
            keep=verb.startswith(("Keep ","Use ","I still want ","Stick with "))
            drop=verb.startswith(("Drop ","Skip ","I changed my mind","Forget ","Ignore "))
            assert keep!=drop and keep==(tail in PICK),prompt
        assert a==(first if tail in PICK else last),prompt
    else:
        assert selected(prompt,((first,),(last,)))==(0 if a==first else 1),prompt


def check():
    import spotlight_cases as c
    data=c.deck()
    held={x[2]for x in data}
    assert len(data)==len(held)==1080
    assert Counter(t[0]for t in data)=={k:g*n for k,g,n in zip(c.SETS,c.GROUPS,c.SIZES,strict=True)}
    for k,j,q,w,v in data:audit(q,w,v,k in c.SETS[:4])
    def check_quartet(t,q):
        a,b,d,e=t
        assert a[1:]==e[1:]==d[:0:-1]==b[:0:-1]
        assert len(set(x[0]for x in t))==4
        for x,y in ((a,b),(d,e)):
            first=min(x[1:],key=x[0].index)
            assert first==min(y[1:],key=y[0].index)
            end=x[0].index(first)+len(first)
            assert (x[0][:end]==y[0][:end])==q
        assert a[0].index(a[1])<a[0].index(a[2]) and d[0].index(d[1])<d[0].index(d[2])
    # Positions 0 and 3 choose the first topic by identity but not by mention.
    for k in c.SETS[4:8]:
        seq=[x[2:]for x in data if x[0]==k]
        for j in range(0,len(seq),4):check_quartet(seq[j:j+4],k!="early")
    for i in (1,2,3):
        early,late=(c.curriculum(i,k)for k in c.TRAIN)
        assert len(early)==len(late)==4096
        assert [v[1:]for v in early]==[v[1:]for v in late]
        for k,t in enumerate((early,late)):
            assert len({r[0]for r in t}&held)==0
            for j,(p,a,b)in enumerate(t):audit(p,a,b,j<2240)
            for j in range(2240,3776,4):check_quartet(t[j:j+4],bool(k))
            assert sum(not x[1]for x in t)==320
    print("verified all 24576 training and 1080 held instructions, chronology and role balance")


if __name__=="__main__":check()
