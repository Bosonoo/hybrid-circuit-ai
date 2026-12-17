"""Development prompts and supervised relative intent. Never imported by Draft."""
import math
import numpy as np

SIZES=("short","medium","long")
EXTENT=(16.,26.,36.)
DIRECTIONS=("east","southeast","south","southwest","west","northwest","north","northeast")
PRACTICE=("Draw a {} line {}.","Please draw a {} line {}.","Draw a {} line to the {}.",
          "Draw a {} stroke {}.","Now draw a {} stroke {}.","Can you draw a {} line {}?",
          "Draw a {} line going {}.","Draw a {} stroke to the {}.")
DENY=("Do not draw a {} line {}.","Never draw a {} line {}.","Imagine you draw a {} line {}.",
      "Do not draw a {} stroke {}.","Never draw a {} stroke {}.","Don't draw a {} stroke {}.",
      "Don't draw a {} line {}.","Do not draw a {} line going {}.")
FRESH=("Please draw a {} stroke {}.","Draw a {} line {} now.",
       "Can you draw a {} stroke {}?","Draw a {} stroke going {}.",
       "Draw a {} line {} please.","Now draw a {} line {}.",
       "Please draw a {} line to the {}.","Draw a {} stroke {} now.")
HOLD=("Don't draw a {} line now going {}.","Never draw a {} line to the {}.",
      "Do not draw a {} stroke going {}.","Imagine you draw a {} stroke {}.",
      "Never draw a {} line {} please.","Please do not draw a {} line {}.",
      "Don't draw a {} stroke to the {}.","Do not draw a {} line {} now.")
MATE=(3,4,5,6,7,2,0,1)
GROUPS=8
ORIGINS=(11310047,11330047)
FIRST=11350039
FIXTURE=11370053


def pairs(held):
    return [(d,k) for d in range(8) for k in range(3) if (d%3==k)==held]


def vector(d,k):
    theta=d*math.pi/4
    return np.array([math.cos(theta),math.sin(theta)])*EXTENT[k]


def phrase(template,d,k):
    q=template.format(SIZES[k],DIRECTIONS[d])
    assert len(q)<48
    return q


def practice(seed,j):
    examples=[]
    for d,k in pairs(False):
        for goal,t in ((1,PRACTICE[j]),(0,DENY[j])):
            examples.append((phrase(t,d,k),d,k,goal))
    order=np.random.default_rng(FIRST+seed+1009*j).permutation(len(examples))
    return [examples[i] for i in order]


def partition(origin,n,held,fresh):
    possible=pairs(held)
    r=np.random.default_rng(origin+19*held+31*fresh)
    perm=r.permutation(len(possible)).tolist()
    row=[possible[perm[i%len(possible)]] for i in range(n)]
    other=[(MATE[d],k) for d,k in row]
    assert all(t in possible for t in other)
    practice={v[0] for j in range(GROUPS) for v in practice_for_check(j)}
    pos,neg=(FRESH,HOLD) if fresh else (PRACTICE,DENY)
    order=r.permutation(8).tolist()
    sentences=[]
    for group,labels in ((row,pos),(other,pos),(row,neg),(row,pos)):
        sentences.extend(phrase(labels[order[(i//len(possible)+i%len(possible))%8]],d,k)
                         for i,(d,k) in enumerate(group))
    assert all((t not in practice)==(held or fresh) for t in sentences)
    return sentences,row+other+row+row


def practice_for_check(j):
    return practice(1,j)


def verify():
    assert len(set(pairs(False)))==16 and len(set(pairs(True)))==8
    assert set(pairs(False)).isdisjoint(pairs(True))
    assert sorted(MATE)==list(range(8))
    for k in (True,False):
        for d,j in pairs(k):
            assert (MATE[d],j) in pairs(k) and MATE[d]!=d
    old={s for j in range(GROUPS) for s,_,_,_ in practice(1,j)}
    assert len(old)==256
    for x in ORIGINS:
        for held in (True,False):
            for fresh in (True,False):
                text,items=partition(x,64,held,fresh)
                assert len(items)==256 and text[:64]==text[192:]
