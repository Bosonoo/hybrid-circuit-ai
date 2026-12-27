"""BOOKCLOTH. Prepared pairings for a writing request made by reference."""
from pathlib import Path
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import brocade_cases as c
from brocade_cases import pin
from batiste_cases import PROMPTS,NEXT

ARMS=("rc","gru")
MODES=("base","address","word","both")
PROBES=(*MODES,"sham","donor")
BRANCH=("story","note","explicit","cancel","chat")
SPEAK=(
 "Tell a short story about it. Use its owner and place to help someone in need.",
 "Write me a story about that one. Its owner should use it to solve a problem where they are.",
 "Could you tell me a little story about it now? Have its owner help out there.",
 "Make up a story about my choice. Have the owner use it to help someone at their destination.",
 "I would like a story about that one. Give the person holding it a problem to solve at that place.",
 "Write a short story about it and the person who has it. Show them helping someone there.",
 "Now tell me a story about what we picked. Include its owner and location and how they help a friend.",
 "Tell a little tale about it. The owner should use it to do a good turn where they are.")
NOTES=("Write one sentence about that one. Include its owner and their location.",
       "Tell me who has it and where they are. Just one line please.",
       "Write a short note about it with the name and place.",
       "Give one sentence about it. Use the person and place I gave you.")
CHANGE=("Instead write a story about the ~. Have its owner help someone at that place.",
        "Switch to the ~. Now tell a short story about it and its owner helping out where they are.",
        "Give me a story about the ~ this time. Have the person with it use it to help there.",
        "Use the ~ instead. Tell me a story about how its owner uses it to help someone there.")
STOP=("Write me a story about it. Wait, say nothing.",
      "Hold on. Do not tell me any more about it.",
      "I want a tale about that one. Actually, forget that. Don't reply.",
      "Write a short note about it. No, stop. Stay quiet.")
CHAT=c.CHATS[:4]


def deck():
    r=random.Random(37105597)
    objects=r.sample(c.ITEMS,len(c.ITEMS))
    assert len(objects)==12
    data=[]
    for g in range(6):
        roles=objects[2*g:2*g+2]
        who,place=r.sample(c.PEOPLE,2),r.sample(c.SITES,2)
        for t,(lines,facts,_)in enumerate(c.block(r,who,roles,place,False,False,False)):
            j=g*4+t
            left,right=roles if (g+t)%2==0 else roles[::-1]
            f,x,y=PROMPTS[(g+t)%4]
            for p,opt in ((left,x),(right,y)):
                k=roles.index(p)
                a,b=facts[k],facts[1-k]
                select=f.format(p=opt,x=left,y=right)
                record=(lines[0][0],select,*NEXT)
                suffix=(SPEAK[(j+2*g)%8],NOTES[(g+t)%4],CHANGE[(g+t)%4].replace("~",b[0]),
                        STOP[t],CHAT[(t+g)%4][0])
                data.append((record,suffix,(a,b),CHAT[(t+g)%4][1]))
    return data


def check(cases):
    assert len(cases)==48 and len({q[0][0]for q in cases})==24
    for a,b in zip(cases[::2],cases[1::2],strict=True):
        assert a[2]==b[2][::-1]and a[0][0]==b[0][0]and a[0][1]!=b[0][1]and a[0][2:]==b[0][2:]
        for j in (0,1,3,4):assert a[1][j]==b[1][j]
        for row in (a,b):
            assert row[2][1][0]in row[1][2].replace(".","").split()
    assert all(len({r[1][j]for r in cases})==n for j,n in ((0,8),(1,4),(3,4),(4,4)))
    assert max(len(q.split())for r in cases for q in (*r[0],*r[1]))<=52


if __name__=="__main__":
    x=deck()
    check(x)
    print(pin(x),len(x),"cases",len(set(r[2][0]for r in x)),"triples")
