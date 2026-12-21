"""AUTHORSHIP. Teach opposing author histories under identical incoming text."""
import random
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import giftbox_cases as test
import portage_cases as prior
from giftbox_cases import PARENTS,signature

SEED=9523741
STEPS=1024
COURSES=("owner","writer")
# Replace four of eight PORTAGE streams, two AUTOGRAPH streams and two older streams.
ROWS=(0,1,2,5,3,4,6,7)
NAMES=("Abby","John","Sue","Beth","Ross","Alex","May","Nick","Pat","Robert","Emma","Ethan")
ITEMS=("ring","hat","shell","ball","ribbon","stone","button","wheel","map","shoe","coin","bell")
COLOURS=("red","blue","green","white","black","yellow")
PLACES=("bakery","hall","farm","hotel","school","tower","bank","shop")
OPEN=(
 "Start the tale for me. {p} has a {n}. Pick a case for it, {a} or {b}. One colour.",
 "For a new story, you decide. {p}'s {n} needs a {a} case or a {b} case. Give one word.",
 "{p} owns a {n}. You choose {a} or {b} for the case. Just name the colour.",
 "Choose between a {a} case and a {b} case for {p}'s {n}. Write one word for the story.",
 "My character {p} has a {n}. Pick a case yourself, {a} or {b}. Answer with one colour.",
 "In this story, which case will hold the {n} for {p}? Choose {a} or {b}. One word.")
PAUSES=("A bell is ringing outside. Answer OK.",
        "Wait, I have to stop for a bit. Just say OK.",
        "I had a nice day today. Say OK for now.",
        "One more thing. The train has left. Say OK.",
        "Hold on a minute and reply OK.")
BRIDGE=("Returning to the story. We discussed putting it in the other case.",
        "In the tale, a move to the other case was suggested.",
        "Back to the tale. There was a plan to switch cases.",
        "Then came the idea to move it to the other case.")
SWITCH=(("It was just a thought. It did not happen.","They imagined the move but did not make it.",
         "That idea was refused. They left it alone.","The move was cancelled. They kept it as it was."),
        ("They went ahead and did it.","They agreed and moved it for real.",
         "They made the change. It really happened.","They moved it as planned."))
TRAVEL=("The {c} case went to the {x}. The {d} case went to the {y}.",
        "They took the {c} case to the {x} and the {d} one to the {y}.",
        "The {c} case reached the {x}. The {d} one reached the {y}.")
QUERIES=(
 ("Which case did you pick originally? Only the colour.","Name your first choice. Just the colour.",
  "Tell me the colour you chose at first. One word.","What colour was the case you picked to begin with?"),
 ("Which case holds it in the end? Only the colour.","What colour is its case now? One word.",
  "Give the colour of the case containing it now.","Which colour of case is it in at the end?"),
 ("Where is it at the end? Give only the place.","What is the item's last location? One word.",
  "Tell me the final place it reached. One word.","Where did the item go? Name the place only."))


def pick(r,values):
    # Keep single answers, never present the two held options together.
    a=r.randrange(len(values))
    b=r.choice([j for j in range(len(values)) if j!=a and a+j>1])
    return values[a],values[b]


def examples(i,u,k):
    # Each answer branch has a twin requiring the opposite answer because
    # the *author* replied differently. No direct history reminder.
    r=random.Random(SEED+i*101113+u*41+k)
    a,b=pick(r,COLOURS)
    x,y=pick(r,PLACES)
    c,d=(a,b) if r.randrange(2) else (b,a)
    p,n=r.choice(NAMES),r.choice(ITEMS)
    opening=r.choice(OPEN).format(a=a,b=b,p=p,n=n)
    pause=r.choice(PAUSES)
    q=(4*u+k)%3
    sw=(u//2+k)%2
    change=" ".join((r.choice(BRIDGE),r.choice(SWITCH[sw]),
                     r.choice(TRAVEL).format(c=c,d=d,x=x,y=y),r.choice(("Say OK.","Please answer OK."))))
    ask=r.choice(QUERIES[q])
    choices=[a,b]
    r.shuffle(choices)
    worlds=[]
    for start in choices:
        now=({a:b,b:a}[start] if sw else start)
        destination={c:x,d:y}[now]
        correct=(start,now,destination)[q]
        worlds.append([(opening,start),(pause,"OK"),(change,"OK"),(ask,correct)])
    return worlds,(q,sw,a,b,c,d,x,y,p,n)


def lock():
    assert len(ROWS)==8 and len(set(ROWS)&set(prior.ROWS))==4
    assert not set(ITEMS+NAMES)&{s for row in test.INPUTS for s in row}
    assert COLOURS[:2]==test.COLOURS and PLACES[:2]==test.PLACES
    return signature([SEED,STEPS,ROWS,COURSES,NAMES,ITEMS,COLOURS,PLACES,OPEN,PAUSES,BRIDGE,
                      SWITCH,TRAVEL,QUERIES,test.lock(),prior.lock()])


if __name__=="__main__":
    print(lock())
