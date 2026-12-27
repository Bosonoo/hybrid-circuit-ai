"""BATONR. Recombining two clauses. The answer is never supplied to the surface."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import baton_cases as b
from baton_cases import word,mark,pin,KINDS,BATCH,code,topics,HEAD

STEPS=1024
COURSES=("locked","mix")
ARMS=tuple(k+"_"+c for k in KINDS for c in COURSES)
HELD=(*b.HELD,"combine","unheard","called_off","example")
LENGTHS=(72,72,48,24,192,48,48,48,48,192,192,48,48)
YES=(
 "use %.","I choose %.","please go with %.","I would like a story about %.",
 "I want %.","the subject I chose was %.","I like the idea of %.","tell me about %.",
 "the topic to keep is %.","my request is about %.","take % as the subject.","write a piece on %.",
 "I'm asking for %.","%. That is what I want.","I have settled on %.","I pick the idea of %.",
 "I need %.","the one I still pick is %.","keep % please.","include % in it.",
 "go ahead with %.","write the story of %.","I'd like you to describe %.","I have decided on %.",
 "make it about %.","concentrate on %.","let the story cover %.","% is my final choice.",
 "I mean %.","I prefer %.","my choice is %.","the subject I am keeping is %.")
NO=(
 "do not use #.","I reject #.","drop the idea of #.","I do not mean #.",
 "skip #.","I withdraw the request for #.","I once thought about #.","the part about # is a quote.",
 "the idea of # is out.","# was just an example.","I have ruled out #.","my earlier pick was #.",
 "I am not asking for #.","# is an idea I discarded.","ignore #.","I cancel the part about #.",
 "the reference to # is withdrawn.","don't pick #.","leave # for later.","don't include #.",
 "that note about # is from someone else.","I had considered using #.","discard the part about #.","leave out #.",
 "this isn't about #.","I changed my mind about #.","I'm dropping #.","# is only background.",
 "I considered #.","it's not #.","I no longer want #.","do not go with # as a topic.")
SHORT=(
 ("use %, leave out #.","leave out #, use %."),
 ("keep % instead of #.","instead of #, keep %."),
 ("I want %, not #.","not #. I want %."),
 ("go with % rather than #.","rather than #, go with %."),
 ("write about % but never #.","never #. Write about %."),
 ("I prefer % to #.","over # I prefer %."),
 ("choose % and reject #.","reject # and choose %."),
 ("tell me about % but ignore #.","ignore # but tell me about %."))
SOLO=(*b.SOLO,"give me a piece about %.","tell a tale about %.","use the idea of %.",
      "make % the topic.","I would like to hear about %.","centre it on %.","what I want is %.")
VOID=(*b.WITHDRAW," The entire request is withdrawn."," That was just an example.",
      " Cancel the whole thing. Say nothing."," Ignore both. No answer.",
      " That whole line was only a quote."," Both are off. Don't write a story.",
      " Actually, I withdraw the whole request."," I no longer want either. Please do not reply.")
EMPTY=("we could say 'use %'. That's an example only.","I once asked about %. I'm just quoting.",
       "someone said 'choose % over #'. I am only telling you what they said.",
       "do you know who chose %?","the words 'pick %' were an example.",
       "did you save the story with %?","we once discussed %.","did anyone pick # or %?",
       "are you familiar with %?","when did we talk about %?","do you remember %?",
       "the sample line was 'use % and leave # out'. I am only showing you a sample.")
INTRO=(*HEAD,"For this piece, ","This is a draft. ","In the next paragraph, ","On this page, ",
       "Here is my request. ","For my story, ","This will be a story. ","As a subject, ","")
SUBJECTS=("a lost glove","the jammed cupboard","an injured sparrow","a cracked telescope",
          "the frozen well","the people on the ferry","a kitten on a ledge","a broken fountain",
          "the hole in the tent","a collapsed wall","the new school","an empty tank",
          "a crack in the pavement","a trip to the moon","a snowman melting","the fire on the hill",
          "the cat in the shed","a missing wheel","the stain on the dress","the rip in the sail",
          "a fallen post","the torn note","a pocket with a hole","a flat football",
          "the sick dog","the picnic in the park","a path to the sea","a fallen tree")
NOVEL=(
 ("I do want you to use %.","the suggestion of # is cancelled."),
 ("I'll keep the one about %.","I'm not after #."),
 ("please write about the subject of %.","leave the option of # aside."),
 ("let us settle on %.","my suggestion of # was only an example."),
 ("I still want you to write about %.","the draft about # no longer applies."),
 ("I am choosing %.","I mentioned # as background only."),
 ("put % into the story.","I was only quoting someone when I said #."),
 ("take the one about %.","I am withdrawing the idea about #."),
 ("do use %.","ignore the suggestion of #."),
 ("I pick the topic of %.","the mention of # was in a quotation."),
 ("this time I'd like %.","I have decided against #."),
 ("% is the one to keep.","# was someone else's suggestion."))
LEAD=("In this next story, ","On another page, ","A short tale please. ","As for the main subject, ")
CANCEL=(" Forget the entire message. No answer."," Cancel both ideas and keep quiet.",
        " Never mind any of this. No reply."," This whole request is an example. Please say nothing.")
RECALL=("I heard 'use % and skip #'. Those are just words from a sample.",
        "I am quoting a note. It said 'keep % instead of #'.",
        "Someone wrote 'I want %, not #'. This is just a quotation.",
        "Here is an example only. 'I prefer % to #.' That was the example.")


def upper(s):
    return s[:1].upper()+s[1:]


def line(h,p):return upper(p)if not h or h.endswith(". ")else p

def shapes(yes,no):return (yes+" "+upper(no),no+" "+upper(yes))


def pair(x,y,form,h,tail="",null=False):
    return [mark(h,line(h,f),u,v,tail,null)for f in form for u,v in ((x,y),(y,x))]


def block(i,j):
    r=random.Random(172569+i*8393+j*57)
    # No adjacent approval/rejection pair separated by 16 on the circle.
    while True:
        keys=r.sample(range(32),3)
        if len({k%16 for k in keys})==3:break
    # Pair both orders, so a position is not a label for the topic.
    o=[[],[]]
    mix=keys[1:]+keys[:1]
    h=r.choice(INTRO)
    for p,k in enumerate(keys):
        x,y=topics(r)
        for ix,t in enumerate((k,mix[p])):
            o[ix].extend(pair(x,y,shapes(YES[k],NO[t]),h))
    both=pair(*topics(r),r.choice(SHORT),r.choice(INTRO))
    for k in range(4):
        h=r.choice(INTRO)
        x,y=topics(r)
        one=r.choice(SOLO+YES)
        ix=r.randrange(len(YES))
        two=r.choice(shapes(YES[ix],NO[ix])if r.randrange(2)else r.choice(SHORT))
        common=r.choice(EMPTY)
        both.extend((mark(h,line(h,one),x),mark(h,line(h,one),x,tail=r.choice(VOID),silent=True),
                     mark(h,line(h,two),x,y,r.choice(VOID),True),
                     mark(h,line(h,common),x,y if "#"in common else "",silent=True)
                     if k!=3 else (r.choice(b.QUIET),(0,),())))
    order=r.sample(range(BATCH),BATCH)
    return [[(q+both)[x]for x in order]for q in o]


@lru_cache(None)
def deck():
    data=list(b.deck())
    r=random.Random(54901637)
    codes=r.sample(range(216),96)
    pairs=r.sample([(x,y)for k,x in enumerate(SUBJECTS)for y in SUBJECTS[k+1:]],48)
    keys=r.sample(range(32),32)*2
    def add(panel,j,t,example):
        msg,sites,rival=example
        data.append(dict(panel=panel,j=j,part=t,line=msg,sites=sites,rival=rival))
    for j in range(48):
        h=LEAD[(j//2+j%2)%4]
        a=keys[j//2]
        y,z=NOVEL[j//2%12]
        for ix,(name,form)in enumerate((("combine",shapes(YES[a],NO[(a+16)%32])),
                                  ("unheard",shapes(y,z)))):
            k=j//2+ix*24
            x,w=pairs[k]if j%2==0 else ("xo"+code(codes[k*2],False)[2:],"xo"+code(codes[k*2+1],False)[2:])
            if r.randrange(2):x,w=w,x
            for u,v in enumerate(pair(x,w,form,h)):add(name,j,u,v)
        add("called_off",j,0,mark(h,line(h,form[j%2]),x,w,CANCEL[j//2%4],True))
        add("example",j,0,mark("",RECALL[j//2%4],x,w,"",True))
    return data


def audit():
    held=deck()
    assert len(YES)==len(NO)==32
    assert len(held)==1080 and tuple(sum(x["panel"]==p for x in held)for p in HELD)==LENGTHS
    assert not set(SUBJECTS)&set(b.EXTRA+b.TRAIN_TOPICS)
    m={x["line"]for x in held}
    assert len(m)==1071
    print("BATONR",pin(held),len(held),len(m))
    for i in (1,2,3):
        recipes=list(zip(*(block(i,j)for j in range(1,STEPS+1)),strict=True))
        live=padded=0
        for u,v in zip(*recipes,strict=True):
            assert len(u)==len(v)==32
            def stats(a):return Counter(x for line,_,_ in a for x in word.findall(line))
            assert stats(u)==stats(v)
            def spans(a,t):
                return Counter(tuple(word.findall(z[0])[j-1]for j in z[t]if j)for z in a)
            assert spans(u,1)==spans(v,1)and spans(u,2)==spans(v,2)
            assert not m&{x for x,_,_ in u+v}
            assert sum(z[1]==(0,)for z in u)==sum(z[1]==(0,)for z in v)==12
            live+=sum(stats(u).values())
            padded+=max(len(word.findall(line))for line,_,_ in u+v)*32
        print(i,pin(recipes[0]),pin(recipes[1]),live,padded,flush=True)


if __name__=="__main__":audit()
