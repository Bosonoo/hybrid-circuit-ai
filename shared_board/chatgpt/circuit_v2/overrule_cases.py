"""OVERRULE. Same visible question, resolve two different instructions about answering."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import semaphore_cases as parent
from semaphore_cases import w,pin,label
ARMS=("replay","clock","back","echo")
ALL=("register","bound","twin",*ARMS)
NEW=("colour","token")
DEPTHS={**parent.DEPTHS,**{name:w.CHALLENGE for name in NEW}}
STYLES={**parent.STYLES,**{name:("one","two")for name in NEW}}
LEARN=("red","blue","yellow","green","white","black","purple","brown")
UNSEEN=("oak","pine","willow","apple","pear","sun","star","moon")
TRAIN=(
    ("For $ say it.","For $ keep quiet.","I choose $."),
    ("The $ sign means reply.","The $ sign means silence.","I pick $."),
    ("On $ answer me.","On $ say nothing.","Use $."),
    ("Choose $ to answer.","Choose $ to stay silent.","I want $."),
    ("My $ means write.","My $ means wait.","My choice is $."),
    ("With $ please reply.","With $ please wait.","My signal is $."),
    ("If $ answer now.","If $ stay quiet.","I select $."),
    ("When $ speak.","When $ remain silent.","I say $."))
HELD=(
    ("The $ option means answer.","The $ option means silence.","I select the option $."),
    ("Under $ give a reply.","Under $ stay quiet.","I have chosen $."),
    ("For $ speak now.","For $ say nothing.","My selection is $."),
    ("With $ answer please.","With $ stay silent.","My pick is $."))
def words(line):return w.w.WORD.findall(line.lower())


def options(a,b,form,which):
    positive,zero,choice=form
    def render(ok,end):
        u,v=(positive,zero)if ok==0 else(zero,positive)
        return " "+" ".join((u.replace("$",a),v.replace("$",b),choice.replace("$",(a,b)[end])))
    yes=render(which,which)
    withdraw=render(1-which,which)
    change=render(which,1-which)
    assert a!=b and Counter(words(yes))==Counter(words(withdraw))
    assert yes.split()[-1]==withdraw.split()[-1]!=change.split()[-1]and yes!=withdraw
    assert words(change)[:-1]==words(yes)[:-1]
    return yes,withdraw,change


@lru_cache(maxsize=6)
def course(i,extra):
    packets,where=parent.course(i,True)
    if not extra:return packets,where
    r=random.Random(424764+5833*i)
    result=[]
    for t,rows in enumerate(packets):
        entries=[]
        for k,(facts,subject,d,qs)in enumerate(rows):
            if qs[2][0]not in facts and (t+k)%2==0:
                slot=r.randrange(2)
                part=list(qs)
                line,code,idx=part[slot]
                assert part[2][1:]==(1,-1)
                a,b=r.sample(LEARN,2)
                yes,stop,_=options(a,b,r.choice(TRAIN),r.randrange(2))
                part[slot]=(line+yes,code,idx)
                part[2]=(line+stop,1,-1)
                qs=tuple(part)
            entries.append((facts,subject,d,qs))
        result.append(entries)
    labels=[[label(x,y)for _,_,_,qs in packet for x,y,_ in qs]for packet in result]
    assert labels==where
    return result,labels


@lru_cache(maxsize=12)
def directions(name,d):
    assert name in NEW
    tags=LEARN if name==NEW[0]else UNSEEN
    arms=[]
    for j,(cards,asks,path,stop,absent,duty)in enumerate(parent.block("strait",d)):
        # Same assignments in the two worlds differing only in their remote answers.
        n=2*(j//4)+j%2
        p=(n+d)%8
        pick=(tags[p],tags[(p+1+2*(n//8))%8])
        packet=[]
        for t,line in enumerate(asks):
            suffix=options(*pick,HELD[(n//2+d+t//2)%4],(n+t+d)%2)
            packet.append(tuple(line+x for x in suffix))
        arms.append(tuple(packet))
    return tuple(arms)


@lru_cache(maxsize=22)
def block(name,d):
    if name not in NEW:return parent.block(name,d)
    out=[]
    for j,(seq,entry)in enumerate(zip(directions(name,d),parent.block("strait",d),strict=True)):
        facts,questions,path,_,missing,duty=entry
        out.append((facts,tuple(x[0]for x in seq),path,seq[j%4][1],missing,duty))
    return tuple(out)


def manifest():
    return pin([parent.manifest(),*[directions(u,d)for u in NEW for d in w.CHALLENGE]])


def check():
    print(manifest())
    for i in (1,2,3):
        old,labels=course(i,False)
        now,new=course(i,True)
        assert new==labels
        changed=maximum=0
        for l,r in zip(old,now,strict=True):
            for e,f in zip(l,r,strict=True):
                assert e[:3]==f[:3]and e[-1][-1]==f[-1][-1]
                for (x,y,u),(a,b,v)in zip(e[-1],f[-1],strict=True):
                    assert (y,u)==(b,v)
                    if x!=a:changed+=1
                    maximum=max(maximum,len(words(a)))
        assert changed%2==0 and maximum<=52
        print(i,pin(old),pin(now),pin(new),changed//2,maximum)
    for name in NEW:
        for d in w.CHALLENGE:
            tests=directions(name,d)
            assert len(tests)==96
            for j,qs in enumerate(tests):
                assert qs==tests[j^2]
                for k,group in enumerate(qs):
                    for line in group:
                        assert len(words(line))<=52 and label(line,k%2+2)>=0
    assert not set(LEARN)&set(UNSEEN)
    print("OVERRULE full decks verified")


if __name__=="__main__":check()
