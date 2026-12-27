"""BROCADE. Sources and splits. Every turn is (visible line, practice span recipe, examiner facts)."""
from pathlib import Path
import sys,random,itertools,hashlib,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import brocade_events as prose
import damask_cases as d
from hemstitch_cases import pin

ITEMS=tuple(prose.SCENES)
PEOPLE=d.q.NAMES
SITES=d.q.PLACES
PREFIX=905201
ROLES="~*+"
NEWS="note"
TALE="story"
SHORT=("holder","place")
CANCEL="stop"
DIALOGUE="chat"
TYPES=(*SHORT,NEWS,TALE,CANCEL,DIALOGUE)
PANELS=("familiar","wording","values","updates","goal")
ASK={
"holder":("Who has the ~?","Who has the ~ now?","Name the person with the ~.",
          "Who is carrying the ~?","Who has my ~?"),
"place":("Where is the ~?","Where did the ~ go?","Where can I find the ~?",
         "Give the place for the ~.","Where is the ~ now?"),
NEWS:("Write one sentence about the ~. Include who has it and where.",
      "Can you tell me who has my ~ and where it is? One sentence, please.",
      "Say who is carrying the ~ and where they went. Use one sentence.",
      "I need a sentence about who has the ~ and where I can find them.",
      "Write a note about the ~. Tell me the name and the place.",
      "Write one line about the ~ with its owner and the place.",
      "I want a short note about who has the ~ and where it went.",
      "Give me a short reply about the ~, its owner and the place.",
      "Who has the ~ and where are they? Write a sentence."),
TALE:("Write a short story about the person with the ~ using it to help someone at that place.",
      "Tell a story about the ~. Show its owner helping someone. Include the name and the place.",
      "Make up a short story about the ~. The person carrying it should use it to help someone there.",
      "Tell me a little story where the owner of the ~ uses it to fix a problem at that place.",
      "Can you write a story about the ~ helping someone? Use the person and place I gave you.",
      "Tell a short tale about the ~, the person who has it and how they help someone there.",
      "Write me a story in which the person with the ~ helps out. Use the facts above.",
      "Write a story about the ~. Give its owner a problem to solve at their destination."),
CANCEL:("Do not tell me where the ~ is.","Who has the ~? Do not answer.",
        "Only read this. Do not write a story about the ~.",
        "Please stay quiet about the ~.","No reply. I was thinking about the ~.",
        "Do not give me a note about the ~. Wait.","Tell me about the ~. Actually, wait.",
        "Write a story about the ~. Stop, I changed my mind.",
        "Do not reply to this question. Who has the ~?","Where is the ~? I withdraw the question."),
}
HELD={
"holder":("Whose hands is the ~ in?","Tell me who is taking care of the ~."),
"place":("Where should I go for the ~?","Where has the ~ ended up?"),
NEWS:("Give me one line saying which person to ask for the ~ and where to go.",
      "I'm trying to collect the ~. Tell me the person's name and location in a sentence."),
TALE:("Write a little piece of fiction. Have whoever has the ~ put it to good use where they are.",
      "Give me a tale in which the person carrying the ~ lends someone a hand at their destination."),
CANCEL:("I almost asked where the ~ is. Hold your answer.",
        "Please write a tale about the ~. I've changed my mind. Say nothing.")}
QUICK=(" Just the answer."," One word only."," Give one word."," In one word.","")
HOLD=(" Just one word this time."," Give the name only, please.")
WAIT=(" Just read this."," Say nothing yet."," Wait for my question."," Do not reply.")
QUIET=(" Keep this in mind without replying."," Just listen for a bit.")
OWN=("The ~ is with *.","* has the ~.","* carries the ~.","The ~ belongs to *.",
     "* is carrying the ~.","* took the ~.","* is holding the ~.","* holds the ~.")
MOVED=("* went to the +.","* is at the +.","* stays in the +.","* moved to the +.",
       "* arrived at the +.","* waits at the +.")
ALT=(("* is looking after the ~.","The ~ stays with *."),("* is over at the +.","* went down to the +."))
NOTES=("* has the ~ at the +.","The ~ is with * at the +.",
       "You can find * and the ~ at the +.","* took the ~ to the +.",
       "The person with the ~ is * at the +.","At the +, * has the ~.",
       "Look for * at the + with the ~.","* is at the + with the ~.")
CHATS=(("Hello.","Hello! How can I help?"),("Can we talk?","Of course. What would you like to talk about?"),
       ("Thanks for your help.","You're welcome."),("Can you wait until I decide?","Yes, I can wait."),
       ("Good morning.","Good morning!"),("I'm not sure what I want to make.","Would you like a suggestion?"),
       ("Can you help me with a story?","Yes. What would you like the story to be about?"),
       ("How are you today?","I'm here and ready to help."),
       ("I need some help.","What would you like help with?"))
# Third party text, delivered messages and keyboard focus are outside the study.
CHANGES=(("Just imagine that ","Suppose that ","Only in a story, ","What if ","Pretend that "),
         ("I confirm that ","It is true that ","This happened. ","In fact, ","A real change. "))
PATCH=("Only think about this possibility. ","Here is what really happened. ")


def text(template,roles):
    out=template
    for k,v in zip(ROLES,roles,strict=True):out=out.replace(k,v)
    return out


def say(rng,kind,roles,variant=False,goal=False):
    if kind==DIALOGUE:
        a,b=rng.choice(CHATS)
        return (a,b,kind,(),())
    x=roles[0]
    prompt=rng.choice((HELD if variant else ASK)[kind])
    if kind in SHORT:
        prompt+=rng.choice(HOLD if variant else QUICK)
    if goal:
        assert kind==TALE
        want=prose.SCENES[x].objective
        prompt=f"Write a short story where the person with the ~ uses it to {want}. Use their name and location."
    response=""
    if kind=="holder":response="*"
    if kind=="place":response="+"
    if kind==NEWS:response=rng.choice(NOTES)
    if kind==TALE and not goal:response=prose.tale(rng,x)
    return (prompt.replace("~",x),response,kind,roles,())


def block(rng,people,things,sites,variants,change,held):
    # Hold the language and the near-identical question fixed within an assignment group.
    own,where=ALT if variants else (OWN,MOVED)
    verbs=[rng.choice(forms)for forms in (own,own,where,where)]
    order=[0,1,2,3]
    rng.shuffle(order)
    hush=rng.choice(QUIET if variants else WAIT)
    item=things[0]
    g=rng.randrange(2)
    # Updates move a named person, independently of the requested owner.
    prefix=PATCH if held else tuple(rng.choice(v)for v in CHANGES)
    step=rng.choice(("* moved to the +.","* is now at the +.","* went to the +."))
    for a,b,real in itertools.product(range(2),range(2),range(2)if change else (0,)):
        who=[people[v^a]for v in range(2)]
        locations=[sites[v^b]for v in range(2)]
        claims=[(things[j],who[j],locations[j^a])for j in range(2)]
        claims.extend((item,people[j],locations[j])for j in range(2))
        lines=[text(v,t)for v,t in zip(verbs,claims)]
        pre=" ".join(lines[k]for k in order)+hush
        contacts=list(zip(things,who))+list(zip(people,locations))
        turns=[(pre,"","account",(),tuple(contacts))]
        if change:
            revised=prefix[real]+text(step,(item,people[g],sites[2]))+" Just listen."
            connections=((people[g],sites[2]),)if real else ()
            turns.append((revised,"","amend",(),connections))
            if real:locations[g]=sites[2]
        roles=[(things[t],who[t],locations[t^a])for t in range(2)]
        yield turns,roles,(a,b,real,g)


def train(i,j):
    r=random.Random(PREFIX+70057*i+239*j)
    result=[]
    # One story, one sentence, one factual answer and one conversation or stop.
    for k,task in enumerate((TALE,NEWS,r.choice(SHORT),DIALOGUE if j%3==0 else CANCEL)):
        who=r.sample(PEOPLE,2)
        items=r.sample(ITEMS,2)
        places=r.sample(SITES,3)
        change=r.random()<.5
        sets=list(block(r,who,items,places,False,change,False))
        pick=r.randrange(len(sets))
        twin=pick^r.choice((1,2,4)if change else (1,2))
        state=r.getstate()
        for idx in (pick,twin):
            r.setstate(state)
            turns,roles,_=sets[idx]
            answer=say(r,task,roles[0])
            follow=say(r,r.choice(SHORT),roles[1])
            result.append(tuple([*turns,answer,follow]))
    return result


def exam(i,panel):
    assert panel in PANELS and i in (1,2,3)
    wording=panel=="wording"
    rare=panel in ("values","updates")
    edit=panel=="updates"
    # Goal reuses the familiar assignment and varies only what is requested.
    r=random.Random(13997+29*i+(111 if wording else 222 if rare else 0)+(333 if edit else 0))
    fresh=d.FRESH
    group=r.sample(ITEMS,12)
    deck=[]
    for k,item in enumerate(group):
        people=r.sample(fresh[0]if rare else PEOPLE,2)
        sites=r.sample(fresh[2]if rare else SITES,3)
        things=[item,r.choice([x for x in ITEMS if x!=item])]
        frames=list(block(r,people,things,sites,wording,edit,True))
        token=r.getstate()
        for prefix,roles,code in frames:
            r.setstate(token)
            # Deployment sees the current string only. No practice prose here.
            branches={}
            for task in ("holder","place",NEWS,TALE,CANCEL):
                line,_unused,kind,val,_=say(r,task,roles[0],wording)
                if task==TALE and panel=="goal":
                    line=say(random.Random(337),task,roles[0],wording,True)[0]
                branches[task]=line
            follow=say(r,"place",roles[1],wording)[0]
            deck.append((tuple(v[0]for v in prefix),branches,tuple(roles),follow,code))
    return deck
