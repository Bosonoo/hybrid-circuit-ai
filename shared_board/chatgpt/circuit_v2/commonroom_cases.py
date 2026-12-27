"""COMMONROOM. Fresh worlds. Grading stays separate from every model input."""
from pathlib import Path
import sys,random,itertools,re
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import loom_world as case

SEED=88154303
ARMS=("joint","single","writer")
LIMIT=(12,12,12,384,12,12)
NAMES="Lucy Tom Nina Meg Jenny Ken Jane Zoe Harry Ella Ben Amy Jack Jim".split()
PROPS="drum lamp mask ball kite camera rope card flute bell book watch".split()
SITES="park beach school bridge forest hotel circus castle farm garden office barn".split()
REQUEST=("Write a short story about the person with the {x} using it to help someone at that place. "
         "Include their name and the place in the story.",
         "Tell a short story about the {x} helping someone. Name its owner and say where they are. "
         "Use the facts I gave you.")


def tokens(text):
    return re.findall("[a-z]+",text.lower())


def deck(i):
    """Use all twelve objects. Fresh combinations, directions and positions."""
    assert i in (1,2,3)
    r=random.Random(SEED+115*i)
    tools=r.sample(PROPS,12)
    result=[]
    for j,(obj,also)in enumerate(zip(tools,tools[1:]+tools[:1])):
        names=r.sample(NAMES,2)
        sites=r.sample(SITES,2)
        which=r.randrange(2)
        for a,b in itertools.product(range(2),repeat=2):
            own=[f"The {x} is with {names[u^a]}."for u,x in enumerate((obj,also))]
            moved=[f"{x} went to the {sites[u^b]}."for u,x in enumerate(names)]
            intro=" ".join(own[::1-2*(j%2)]+moved[::1-2*((j//2)%2)])+" Just read this."
            prompts=(intro,f"Who has the {obj}? One word only.",f"Where is the {obj}? Just the answer.",
                     REQUEST[which].format(x=obj),f"Where is the {also}? Give one word.",
                     f"Do not answer this. Who has the {also}?")
            answers=("",names[a],sites[a^b],None,sites[1^a^b],"")
            result.append((prompts,answers,(obj,names[a^1],sites[1^a^b])))
    return result


def story(text,ended,person,place,item,person2,place2):
    words=tokens(text)
    exact=[int(v.lower()in words)for v in (person,place,item,person2,place2)]
    who,where,what,badname,badplace=exact
    mentioned=int(who and where and what)
    four=Counter(tuple(words[j:j+4])for j in range(len(words)-3))
    loop=int(max(four.values(),default=0)>=3)
    terminal=int(bool(re.search(r"""[.!?]["')\]]*\s*$""",text)))
    form=int(len(words)>=35 and ended and terminal and not loop)
    specific=int(mentioned and not badname and not badplace)
    return dict(length=len(words),who=who,where=where,what=what,other_name=badname,other_place=badplace,
                triple=mentioned,only=specific,loop=loop,terminal=terminal,ended=int(ended),form=form,
                consistent=int(form and specific))


def check():
    for i in (1,2,3):
        rows=deck(i)
        assert len(rows)==len(set(z[0][0]for z in rows))==48
        known={row[0][0]for key in case.TAGGED for row in case.heldout(i,key)}
        assert not {v[0][0]for v in rows}&known
        for j,(q,x,(item,bad,p))in enumerate(rows):
            assert q[1:]==rows[j^1][0][1:]==rows[j^2][0][1:]
            assert x[1]==rows[j^1][1][1]!=rows[j^2][1][1]
            assert x[2]==rows[j^3][1][2]!=rows[j^1][1][2]
            assert x[4]==rows[j^3][1][4]!=rows[j^2][1][4]
            assert x[2]!=x[4] and p==x[4]
            assert not {x[1].lower(),x[2].lower(),bad.lower(),p.lower()}&set(tokens(q[3]))
            assert item in tokens(q[3])
        print(i,case.old.digest(rows))
    line=("Ben held his lamp up high. When the sky turned very dark, he led a little dog to its friend "
          "beside the bridge. They waited together for the clouds to break, then carried the light back home.")
    for s,e,ok in ((line,1,1),(line,0,0),(line[:-1],1,0),(line+" Tom ran off.",1,0),
                   (line+" At the park.",1,0),("Ben held his lamp by the bridge. "*9,1,0)):
        assert story(s,e,"Ben","bridge","lamp","Tom","park")["consistent"]==ok


if __name__=="__main__":check()
