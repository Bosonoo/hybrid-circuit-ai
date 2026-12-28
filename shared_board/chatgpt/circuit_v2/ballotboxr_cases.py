"""BALLOTBOXR. Counterbalance which of two directives physically comes first."""
from pathlib import Path
import sys,random,re
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cuepostr_cases as base
from cuepostr_cases import c,extra,old,earlier,deck,POINT,WRITE,pin,CUES,NEG,evaluate,evaluation,audit
from ballotbox_teach import selected


def invert(s):
    (a,b),=[cue for cue in CUES if all(part+" "in s for part in cue)]
    first,last=sorted((s.index(a+" "),s.index(b+" ")))
    assert 0<first<last
    return s[:first]+s[last:]+" "+s[first:last].rstrip()


def make(i):
    course=base.lessons(i)["paired"]
    updated=course.copy()
    counts=Counter()
    def bag(line):return Counter(re.findall("[A-Za-z]+|[.,!?]",line))
    rng=random.Random(2900061+1091*i)
    # Each consecutive pair in practice has the same presentation order and both assignments.
    # Rotate both members or neither. Keep equal numbers by type in every practice block.
    blocks={(r,v):[]for r in range(64)for v in ((0,2),(0,1),(1,2))}
    for j in range(0,len(course),22):
        for n in (14,16,18,20):
            k=j+n
            group=tuple(sorted((course[k][1],course[k+1][1])))
            blocks[j//220,group].append(k)
    for (_,group),ids in blocks.items():
        assert len(ids)==(20 if group==(0,2)else 10)
        for pos in rng.sample(ids,len(ids)//2):
            for k in (pos,pos+1):
                text,y=course[k]
                other=invert(text)
                assert other!=text and invert(other)==text and bag(text)==bag(other)
                assert selected(other,y)!=selected(text,y)
                counts[group]+=1
                updated[k]=(other,y)
    assert counts=={(0,2):1280,(0,1):640,(1,2):640}
    held={r[2]for r in evaluation()}
    for k,(line,y)in enumerate(updated):
        if k%22>=14:assert line not in held
    return updated


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    print(audit())
    for i in (1,2,3):
        q=make(i)
        print(i,pin(q))
