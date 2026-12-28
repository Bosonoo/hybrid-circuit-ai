"""COUNTERPOINT. One visible account, changing needs and tools. No solutions supplied."""
from pathlib import Path
from functools import lru_cache
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
from promptbook_cases import pin,pattern,CUES,COMMAND,HOLD,b

FAMILIES=(
 (("lamp","whistle"),("warning a cyclist about a fallen tree on a dark path",
                      "calling a fishing boat back to shore after sunset")),
 (("rope","blanket"),("moving an injured dog without making it walk",
                     "building a shelter from branches in the rain")),
 (("drum","flute"),("drawing attention to a charity stall in a busy market",
                    "settling a frightened horse with a quiet rhythm")),
 (("card","camera"),("keeping a record of the way the tent poles fit together",
                     "showing someone which suitcase was left on the train")),
)
ARMS=("greedy","ordinary","warm","depart")
ROOT="v2counterpoint28"


@lru_cache(None)
def deck():
    rng=random.Random(2811921)
    people=rng.sample(b.PEOPLE,8)
    sites=rng.sample(b.SITES,8)
    examples=[]
    for j,(tools,needs)in enumerate(FAMILIES):
        s=2*j
        prefix,roles,_=rng.choice(list(b.block(rng,people[s:s+2],tools,sites[s:s+2],False,False,False)))
        opening=prefix[0][0]
        def add(panel,meaning,first,second,who,text):
            local=(roles[who],roles[1-who])
            follow="Where is the "+local[1][0]+" now? Answer with just the place."
            assert all(len(pattern.findall(v))<=52 for v in (opening,text,follow))
            assert all(a not in text and z not in text for t,a,z in roles)
            examples.append((j,panel,meaning,first,second,who,opening,text,local,follow))
        for trial,need in enumerate(needs):
            for working in (0,1):
                # Keep order and all the other words fixed within each reversal.
                states=("working","broken")[::1-2*working]
                x,y=("The "+u+" is "+v+"."for u,v in zip(tools,states,strict=True))
                scene=(x+" "+y)if j%2==0 else (y+" "+x)
                text=scene+" Write a short story where the owner of the working tool helps with "+need+". Use their name and location."
                add("new",need,trial,working,working,text)
        owner=j%2
        obj=tools[owner]
        goal=CUES[obj][j%3][1]
        old=COMMAND.replace("~",obj)+"Make it about "+goal+"."
        add("known",goal,-1,owner,owner,old)
        add("cancel","",-1,owner,owner,old+HOLD)
    assert len(examples)==24 and len({r[7]for r in examples})==24
    return tuple(examples)


def audit():
    from collections import Counter
    for a in range(0,24,6):
        block=deck()[a:a+6]
        assert len({r[6]for r in block})==1
        for r,t in zip(block[:4:2],block[1:4:2],strict=True):
            assert r[8]==t[8][::-1] and r[2]==t[2]
            assert Counter(r[7].lower().split())==Counter(t[7].lower().split())
        for j in range(2):
            l,r=block[j],block[j+2]
            assert l[7].replace(l[2],"")==r[7].replace(r[2],"")and l[8]==r[8]
    print("COUNTERPOINT",pin(deck()),len(deck()),max(len(pattern.findall(r[7]))for r in deck()))


if __name__=="__main__":audit()
