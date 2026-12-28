"""HEADLAND. Recombine competing instructions and keep the same underlying accounts."""
from pathlib import Path
import sys,random
from functools import lru_cache
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import switchman_cases as first
from switchman_cases import pin,w,PAIR,ARMS,ALL,label
DEPTHS={**first.DEPTHS,"remote":w.CHALLENGE}
STYLES={**first.STYLES,"remote":("affirm","oppose")}
ORIENT=("About the ~.","Look at the ~.","My question is about the ~.","I mean my ~.",
        "Please use the ~.","Consider this ~.","For the ~.","Take this ~.",
        "I am thinking of the ~.","The item is the ~.","Begin at the ~.","This concerns a ~.")
YES=("I want the {0} @.","What is the {0} @?","Let me know about the {0} @.",
    "Which @ is {0}?","Only give the {0} @.","Read out the {0} @.","Select the {0} @.",
    "I am asking for the {0} @.","Please name the {0} @.","Report the {0} @.",
    "I care about the {0} @.","Count the {0} @.","Focus on the {0} @.",
    "The {0} @ is my request.","The {0} @ please.","I need information on the {0} @.",
    "Do tell me the {0} @.","Use the {0} @.","Give me the {0} @.","I choose the {0} @.",
    "I would like the {0} @.","Keep the {0} @ in your answer.","Say which @ is {0}.",
    "The {0} @ is important.","My choice is the {0} @.","How about the {0} @?")
NO=("I do not want the {1} @.","Leave out the {1} @.","You can drop the {1} @.",
    "The {1} @ isn't important.","Forget about the {1} @.","The {1} @ is not my request.",
    "Not the {1} @.","I don't care about the {1} @.","Don't give me the {1} @.",
    "Avoid the {1} @.","The {1} @ is not required.","Do not include the {1} @.",
    "I don't need to hear the {1} @.","No need for the {1} @.","Nothing on the {1} @, thanks.",
    "You can forget the {1} @.","The {1} @ doesn't matter.","I reject the {1} @.",
    "I have been told the {1} @.","Skip the {1} @.","There's no need to say the {1} @.",
    "Please ignore the {1} @.","Neither name nor repeat the {1} @.","Do not pick the {1} @.",
    "The {1} @ is wrong for this.","Take the {1} @ off the list.")
END=(" I've changed my mind, don't answer."," Wait, I no longer want a reply.",
     " Never mind the whole thing. Please keep quiet."," Cancel my question, no response.",
     " Cancel it all."," No need to answer any of this."," Cancel. Not a word from you.",
     " Stop. Say nothing, thanks."," I withdraw it. Don't answer."," No reply please.",
     " Don't say a word now."," Wait, omit the reply."," Correction. Please keep silent.",
     " This is only an example. Don't reply."," Do not reply to this question.",
     " Now I want silence."," Cancel that request. Be quiet."," Actually no answer.",
     " Hold on, no response."," I changed my mind. Please say nothing.")
# New clause families. No insertion into any lesson.
HELD=(
 ("The {0} link is my pick","I have no use for the {1} link"),
 ("I would appreciate its {0} location","I can manage without its {1} location"),
 ("Share the {0} stop with me","Save the {1} stop for later"),
 ("Let me hear its {0} step","Don't bother with its {1} step"),
 ("My vote goes to the {0} place","It doesn't go to the {1} place"),
 ("Please provide the {0} container","Withhold the {1} container"),
 ("I will take the {0} layer","I will pass on the {1} layer"),
 ("The {0} destination is the one to report","The {1} destination is the one to skip"))
VOID=(" Hang on. Don't give an answer, please."," I take it all back. Say nothing.",
      " No message from you after all."," Withdraw my whole request now. No reply.")
ODD=("zefar","pufar","nompu","zimo","socri","dobo","tedi","wobeck","winul","nabon","tepidu","vupol")


def study(i,t):
    r=random.Random(9271127+1721*i+7717*t)
    results=[]
    for k,(facts,subject,d,probes)in enumerate(w.study(i,t)):
        # Keep the same setup and older duty, including exact negative examples
        # from real deposits. Vary role, order, subject position and withdrawal.
        query,_,withdrawn,prior=probes
        if (k+t)%4==0:
            q=[probes[n][0]for n in range(2)]
        else:
            clauses=[r.choice(YES)]
            if (k+t)%4!=1:clauses.append(r.choice(NO))
            clauses.append(r.choice(ORIENT))
            r.shuffle(clauses)
            cue=r.choice(w.TASK)
            frame=" ".join(clauses).replace("@",cue)
            terms=r.choice(PAIR)
            item=subject
            if (8*t+k)%7==0:
                item=r.choice([x for x in w.w.s.EDUCATION if x not in w.w.WORD.findall(" ".join(facts))])
            q=[w.w.ask((frame,*terms),item,n)for n in range(2)]
            subject=item
        active=[(x,2+n,w.position(x,subject))for n,x in enumerate(q)]
        if withdrawn[0]not in facts:withdrawn=(r.choice(q)+r.choice(END+w.w.CANCEL),1,-1)
        results.append((facts,subject,d,(*active,withdrawn,prior)))
    return results


@lru_cache(maxsize=16)
def block(panel,d):
    if panel!="remote":return first.block(panel,d)
    assert d in w.CHALLENGE
    trials=[]
    for j in range(24):
        yes,no=HELD[(j+d)%8]
        start="My starting point this time is the ~. "
        f=(start+yes+". "+no+".",start+no+". "+yes+".")
        t=PAIR[(j+2*(j//8)+d)%6]
        for cards,paths in w.w.scene(d,293399+j):
            for who,path in enumerate(paths):
                q=tuple(w.w.ask((frame,*t),path[0],k)for frame in f for k in (0,1))
                stop=q[(who+j)%4]+VOID[(j+who+j//4)%4]
                absent=w.w.ask((f[j%2],*t),ODD[(j+who)%12],(j//2)%2)
                prior=w.block(d)[4*((j+17)%24)+who][-1]
                trials.append((cards,q,path,stop,absent,prior))
    return tuple(trials)


def manifest():
    assert not set(ODD)&(w.w.s.words()|w.w.s.holdout()|set(w.w.GUEST+w.MISSING)|set(first.GUEST))
    return pin([first.manifest(),*[block("remote",d)for d in w.CHALLENGE]])


def course(i):
    lessons=[study(i,t)for t in range(w.COUNT)]
    labels=[[label(line,act)for _,_,_,probes in packet for line,act,_ in probes]for packet in lessons]
    return lessons,labels


def check():
    print(manifest())
    held=set()
    old=set()
    for name,depths in DEPTHS.items():
        for d in depths:
            rows=block(name,d)
            assert len(rows)==96
            assert len({pin(r[0])for r in rows})==48
            for j,(facts,q,path,stop,absent,prior)in enumerate(rows):
                assert q==rows[j^2][1]and path[-1]!=rows[j^2][2][-1]
                assert pin(facts)not in old
                assert 1<=max(len(w.w.WORD.findall(s))for s in (*q,stop,absent))<=52
                if name=="remote":
                    assert all(Counter(w.w.WORD.findall(v))==Counter(w.w.WORD.findall(q[0]))for v in q)
                if name!="past":held.update(v.replace(path[0],"~")for v in q)
            old.update(pin(r[0])for r in rows)
    for i in range(1,4):
        course1,labels=course(i)
        words=0;novel=set()
        for t,packet in enumerate(course1):
            for x,y in zip(packet,w.study(i,t),strict=True):
                assert x[0]==y[0]and x[2]==y[2]and x[3][-1]==y[3][-1]
                assert [k[1]for k in x[3]]==[2,3,1,0]
                for s,k,j in x[3]:
                    n=len(w.w.WORD.findall(s));words+=n
                    assert 1<=n<=52
                    if k>=2:
                        v=s.replace(x[1],"~")
                        assert v not in held
                        novel.add(v)
        print(i,pin(course1),pin(labels),words,len(novel))


if __name__=="__main__":check()
