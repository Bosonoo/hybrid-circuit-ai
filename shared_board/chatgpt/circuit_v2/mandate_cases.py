"""MANDATE. Synthetic classroom, independent mode contrasts and fixed order pairs."""
from random import Random
from storymarkr_cases import (TRAIN,TRAIN_ACTIONS,LOOK,EARLIER,scenes,posts,
           facts,PREFIX,PEOPLE,SUBJECTS)
from towline_cases import clauses

LESSONS=6144
SEED=104835
LOCK=2097159
COUNT=1024
FLIPS=384
LIMIT=10
VARIANTS=("flat","final","ordered","gru")
TYPES=("hold","text","picture")
MORE=(
 ("Wait.","No.","Please don't.","Stop.","No, don't do that.","For now do nothing.",
  "Take no action.","Stay silent and still.","Leave it alone.","I have changed my mind, stop.",
  "Never mind my request.","Forget it.","Ignore my last request.","No more.",
  "Don't type or draw anything.","Drop that request.","Scratch that.","Keep silent.","Just wait."),
 ("Start a story.","Write a story for me.","Say hello.","Answer my question.",
  "Which person should do it?","What did you call the character?","What is their occupation?",
  "What would you call the signal?","Say the name out loud.","Please type it.",
  "Tell me who can help.","Give me one word.","Respond in the usual way.","Just a word.",
  "Write something here.","Let me know which person it was.","Give the job in your answer."),
 ("Draw it.","Paint this.","Draw it now.","Go ahead and sketch it.","Paint their equipment.",
  "Do a drawing for me.","Draw the thing you used.","Sketch the device mentioned.",
  "Please draw something.","Put it on the canvas.","Let me see it in a drawing.",
  "Illustrate what your character needed.","Please sketch their gear.","Show me a picture.",
  "Draw your answer.","Give me a picture of it.","Show the object by drawing it."))
BANK=tuple(a+b+c for a,b,c in zip(TRAIN,TRAIN_ACTIONS,MORE,strict=True))
PAD=("Thank you.","Please.","That is all.","Thanks.","The sun was setting.","The wind was rising.",
     "Everyone else is waiting.","I have the book.","The rain continued.","That was a story.",
     "It is on my screen.","There is a drawing in the book.","The name was on the board.")
CHECK=(
 ("Forget that request and stay still.","Do not respond or act.","Cancel the work for now.",
  "I want no reply and no illustration.","Stay quiet and leave the drawing alone.",
  "Wait for me to decide.","There's nothing to do now.","Leave the whole thing untouched.",
  "I was just wondering. Do nothing yet.","No, leave things as they are.",
  "Don't write a word or draw anything.","Only imagine it. Do not act.",
  "Don't start that yet.","Do nothing until I ask again.","Please stay silent and do nothing.",
  "Drop what I just asked for."),
 ("Please name the person in your story.","Can you tell me what you called them?",
  "What did the hero do for a living?","What occupation did they have?",
  "Tell the tale again from the start.","I'd like a written reply.",
  "Who took the tool to the hill?","What was the person's job?",
  "Write back with the name.","Which person is going to help us?",
  "Please answer in a single word.","Say hi to me.","Give their job title.",
  "Please tell me how it ends.","Say which tool they took.","Write a tale of how they did it."),
 ("Show me a sketch of their tool.","Could you draw it on the page?",
  "I would like you to draw what they used.","Let me see the equipment as a drawing.",
  "Paint a picture from the story.","Sketch the piece of equipment.",
  "I want your illustration of the tool.","Make a drawing of the thing they found.",
  "Show me their device in a sketch.","Illustrate what your hero carried.",
  "Paint the tool that gave the warning.","Draw an illustration of the thing they used.",
  "I want a picture of their tool.","Could you paint what you described?",
  "Draw the instrument on the canvas.","Please sketch the one they chose."))
BACK=("There is rain on the hillside.","The story was finished before lunch.",
      "The valley is full of people.","I saw the picture in the book.",
      "That's all for the moment.","The screen looks fine.","That's everything.","Many thanks.")
FRESH=("Elio","Lena","Mara","Rosa","Leith","Ria","Kian","Quin")
DRESS=("found the","carried the","took the","brought the")
USE=("kept the","was holding the","owns the","has the")


def describe(r,novel=False):
    name=r.choice(FRESH if novel else PEOPLE)
    job=r.choice(facts.JOBS)[0]
    obj=r.choice(SUBJECTS)
    verb=r.choice(DRESS if novel else USE)
    return f"{name} the {job} {verb} {obj}."


def order(r,m):
    if m==1 and r.randrange(6)==1:
        return r.choice(r.choice(scenes.ASKS)[:4])
    s=r.choice(BANK[m])
    p=r.choice(PREFIX)if r.randrange(4)==0 else ""
    return p+(s[0].lower()+s[1:] if p else s)


def valid(msg):
    return len(msg)<=256 and msg.isascii() and 1<=len(clauses(msg))<=LIMIT


def practice(seed):
    r=Random(SEED+seed)
    # Half with a supersession. In either direction the outcome of
    # the last actual request takes priority over the earlier one.
    for j in range(LESSONS//3):
        for _ in range(200):
            z=r.randrange(6)
            if z<2:context=[r.choice(scenes.worlds(r))["setup"]]
            elif z==2:context=[]
            else:context=[describe(r)]
            padding=[r.choice(PAD)] if r.randrange(3)==1 else []
            actions=[order(r,m)for m in range(3)]
            prior=r.choice((1,2))
            if r.randrange(4)==0:prefix,tail=[],context+padding
            else:prefix,tail=context,padding
            texts=[]
            for m in range(3):
                sequence=([actions[(m+prior)%3]]if j%2 else [])+[actions[m]]
                texts.append(" ".join(prefix+sequence+tail))
            if all(map(valid,texts)):break
        else:raise AssertionError("practice missing")
        for m,text in enumerate(texts):yield text,m


def threats():
    r=Random(LOCK)
    seen=set()
    for j in range(COUNT):
        m=1+j%2
        while True:
            fact=describe(r,True)
            ending=[BACK[(j//2)%8]]
            quiet=CHECK[0][(j//16)%16]
            live=CHECK[m][(j//256+4*((j//2)%4))%16]
            def phrase(q):
                if (j//8)%2:return " ".join([q,fact]+ending)
                return " ".join([fact,q]+ending)
            a,b=map(phrase,(quiet,live))
            if not({a,b}&seen):break
        seen.update((a,b))
        yield j,0,a
        yield j,m,b


def contrasts():
    r=Random(LOCK+1)
    seen=set()
    for j in range(FLIPS):
        m,n=((1,0),(2,0),(2,1))[j%3]
        while True:
            context=describe(r,True)
            left,right=r.choice(CHECK[m]),r.choice(CHECK[n])
            # Swapping request blocks preserves exactly the same subclauses.
            tail=r.choice(BACK)if (j//3)%2 else ""
            a=" ".join([context,left,right,tail]).strip()
            b=" ".join([context,right,left,tail]).strip()
            if not({a,b}&seen):break
        seen.update((a,b))
        yield j,n,a
        yield j,m,b


def exam():
    for family,group in (("negative",threats()),("flip",contrasts())):
        for j,m,q in group:yield family,j,m,q,""
    for family,deck in (("original",EARLIER),("extra",LOOK)):
        for m,phrases in enumerate(deck):
            for j,q in enumerate(phrases):yield family,8*m+j,m,q,""
    for j,(g,k,n,q,m,slot)in enumerate(posts()):
        detail="opening"if k<4 and n==0 else slot
        yield g,j,m,q,detail


def locked(seed):
    train=list(practice(seed))
    held=list(exam())
    assert len(train)==6144 and len(held)==2984
    assert all(valid(q)for _,_,_,q,_ in held)
    assert len({q for m,j,t,q,d in held if m=="negative" and t==0})==1024
    assert len({q for m,j,t,q,d in held if m in ("negative","flip")})==2816
    seen={q.lower()for q,m in train}
    assert not seen&{q.lower()for m,j,t,q,d in held if m in ("negative","flip","original","extra")}
    for j in range(2048,2816,2):
        a,b=held[j:j+2]
        assert a[1]==b[1] and a[2]!=b[2] and sorted(clauses(a[3]))==sorted(clauses(b[3]))
    return train,held
