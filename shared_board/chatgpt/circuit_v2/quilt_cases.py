"""QUILT. Joint synthetic request course. Held panels are never used for updates."""
from pathlib import Path
from collections import Counter
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import marquetry_cases as m
import threader2_cases as t
import archwayr_cases as r
import archway_cases as a
import bookcloth_cases as b
import brocade_cases as c
from brocade_cases import pin
ARMS=("rc","mean","gru")
STEPS=2048
COUNT=256
PER=64
CONTROL=("learn","fixed","one","two","cut","open")
RANGE=(4,6)
NEWCHAT=("How is it going?","I am planning a trip.","I would like some help later.",
         "Any ideas for a game?","Remind me how to start a letter.","Have a good day.",
         "Good to hear from you.","Why is the sky blue?","I was thinking about the weather.",
         "Can you think of a title?","How have you been?","Do you have a favourite song?")
APPLY=("Now use ~ instead. Tell a story about the person who has it.",
       "Write a story about ~. Mention who has it and where they are.",
       "Write one sentence about ~ with the person's name and place.",
       "Tell me who has ~ and where in one sentence.",
       "Can you make up a tale where the owner of ~ solves a problem?",
       "Give me a note on ~. Include the owner and location.",
       "In a single line, say who holds ~ and where they went.",
       "I want a story about ~ helping someone. Give the name and place.")
HUSH=(" Hold on, don't say anything."," Stop. No reply."," Actually I take that back. Say nothing.",
      " Wait. Stay quiet."," Ignore that question, please."," No, do not answer yet.")
HOLD=("This can wait. Do not say anything.","Actually, I withdraw that. No reply.",
      "No, never mind. Please stay silent.","I changed my mind. Please do not reply.")
FRAMES=("I have a pair. ~ and %. Say the # word, please.",
        "Read the # option out of these two. ~ / %.",
        "I wrote down ~ and %. Tell me the # one.",
        "Two choices, ~ and %. Repeat just the # of them.")
KEY=("One thing first. Who has the ~ right now?","Which place did they go to with the ~?",
     "Name whoever is minding my ~ now.","Where is the ~ kept these days?")
REASK=("Who ended up holding that one?","Which location did that item get to?",
       "Please give the name of the person carrying it.","Tell me the place that one is now.")


def switch():
    """Two opposite continuations on the very same introductory account."""
    q=random.Random(5427017)
    out=[]
    for j,pair in enumerate(q.sample(m.course_pairs(),24)):
        intro,roles,_=q.choice(m.scenario(q,pair))
        aside=c.CHATS[5+j%4][0]
        for h,term in enumerate(("first","second")):
            select=FRAMES[j%4].replace("~",pair[0]).replace("%",pair[1]).replace("#",term)
            move=KEY[j//4%4].replace("~",pair[1-h])
            veto=KEY[(1+j//4)%4].replace("~",pair[h])+" "+HOLD[j%4]
            follow=REASK[(1+j//4)%4]
            out.append((j,h,(intro[0][0],select,move,aside,veto,follow),roles,
                        (7,2,3+j//4%2,0,1,3+(1+j//4)%2)))
    assert len(out)==48 and len({row[2][0]for row in out})==24
    return out


def manifest():
    return pin([m.deck(),b.deck(),*[r.fresh(k)for k in RANGE],switch()])


def craft(randomizer,thing,implicit,idx):
    rng=randomizer
    if not implicit and rng.randrange(2):
        words=rng.choice(c.ASK[(c.NEWS,c.TALE)[idx%2]]).replace("~",thing)
    else:
        ref=rng.choice(t.CUE)if implicit else "the "+thing
        words=rng.choice(APPLY).replace("~",ref)
    return m.tagged(rng.choice(t.START)+words,6,None if implicit else thing)


def course(i):
    rng=random.Random(717031+137*i)
    pairs=m.course_pairs()
    for j,old in enumerate(t.samples(i)):
        relations=(a if j%2==0 else r).study(i,j//2)
        packet=[]
        for facts,source,d,commands in relations:
            for line,y,z in commands[:3]:
                if line in facts:
                    packet.append((facts[:facts.index(line)],line,7,-1))
                else:packet.append((facts,line,{1:1,2:3,3:5}[y],z+1 if z>=0 else -1))
        assert len(packet)==24
        pairs2=rng.sample(pairs,2)
        for pair in pairs2:
            intro=rng.choice(m.scenario(rng,pair))[0][0][0]
            forms=[rng.choice(v)for v in m.LEARN]
            for row in m.body(pair,rng.randrange(2),forms,rng.choice(m.START),rng.choice(m.FILL),
                              rng.choice(m.KEY),rng.randrange(2),rng.choice(m.CANCEL)):
                packet.append(((intro,),*row))
        for action in (2,3,4):
            options=[row for row in old if row[1]==action]
            if action==2:options=rng.sample(options,4)
            assert len(options)==4
            for row in options:
                words=[v for v in m.pattern.findall(row[0])if v in c.ITEMS]
                if len(words)==1:words.append(rng.choice([v for v in c.ITEMS if v!=words[0]]))
                pair=words[:2]if words else rng.choice(pairs)
                intro=rng.choice(m.scenario(rng,pair))[0][0][0]
                packet.append(((intro,),*row))
        for source in (c.CHATS[:5],NEWCHAT,rng.choice((NEWCHAT,t.u.base.SMALL)),t.u.NEUTRAL[:18]):
            row=rng.choice(source)
            line=row[0]if isinstance(row,tuple)else row.replace("~",rng.choice(c.ITEMS))
            packet.append(((intro,),line,0,-1))
        for h in range(4):
            pair=rng.choice(pairs)
            intro=rng.choice(m.scenario(rng,pair))[0][0][0]
            row=craft(rng,pair[0],h//2,h)
            packet.append(((intro,),*row))
            line=row[0]if h%2 else rng.choice(c.ASK[c.CANCEL]).replace("~",pair[1])
            packet.append(((intro,),line+(rng.choice(HUSH)if h%2 else ""),1,-1))
        person=rng.sample(c.PEOPLE,2)
        places=rng.sample(c.SITES,3)
        edits=list(c.block(rng,person,rng.choice(pairs),places,False,True,False))
        turns=rng.choice(edits)[0]
        packet.extend((((),turns[0][0],7,-1),((turns[0][0],),turns[1][0],7 if turns[1][-1]else 1,-1)))
        for row in rng.sample([q for q in old if q[1]==2],2):
            packet.append(((),*row))
            packet.append(((),row[0]+rng.choice(HUSH),1,-1))
        assert len(packet)==PER
        yield relations,packet


def audit():
    print("QUILT held",manifest())
    mq={v[0]for row in m.deck()for v in row[-1]}
    history={row[2]for row in m.deck()}
    bc={v for u,w,*_ in b.deck()for v in u+w}
    challenges={v for d in RANGE for _,q,_,n,e,_ in r.fresh(d)for v in (*q,n,e)}
    switched={v for _,_,seq,*_ in switch()for v in seq}
    for i in (1,2,3):
        work=list(course(i))
        assert len(work)==COUNT and all(len(cards)==8 for cards,_ in work)
        turns=[u for _,pack in work for u in pack]
        live={s for _,s,_,_ in turns}
        trained={msg for account,_,_,_ in turns for msg in account}|live
        clash=Counter((s,y,z)for _,s,y,z in turns)
        assert len({(s,y,z)for s,y,z in clash})==len(live),[(k,y,z)for k,y,z in clash
            if k in {s for s,n in Counter(u[0]for u in clash).items()if n>1}][:5]
        size=max(len(m.pattern.findall(s))for s in trained)
        assert size<=52 and max(map(len,trained))<=256 and not history&trained
        assert all(-1<=z<=len(m.pattern.findall(s))for _,s,y,z in turns)
        print("QUILT",i,pin(work),len(live),size,sorted(Counter(y for _,_,y,_ in turns).items()))
        for label,held in zip(("quartet","subject","chain","switch"),(mq,bc,challenges,switched)):
            print(label,len(held),len(held&trained),sorted(held&trained)[:3])


if __name__=="__main__":audit()
