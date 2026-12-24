"""TENOR. Synthetic lessons and reserved continuations for the examiner only."""
from itertools import product
from random import Random
import replyformr_cases as r
from incharacter_cases import REQUEST,FRESH_ASK,JOBS
from foreshadow_cases import BLIND
from lampdesk_cases import ASK

SALT=8093611
TRANSFER=(
    ("I'd like only the main character's name, if you remember.",
     "Remind me of the name of the person you made up.",
     "After that story, what do you call the hero?",
     "Can you give just the rescuer's name again?"),
    ("Give me the name followed by their job this time.",
     "What do you call them and what is their trade? Name first.",
     "I'd like the name along with that person's occupation.",
     "I forgot which hero that was. Say the name then the job."),
    ("Please tell the first sentence from beginning to end.",
     "A single full sentence will be quite enough for me.",
     "I'd like just that opening sentence from your story.",
     "Write one sentence about them and leave it there."),
    ("I'd like you to write the entire tale from the beginning.",
     "Take that person and make a complete new story.",
     "Go ahead with the whole adventure right through to the end.",
     "Please tell the rest of the story as well as the opening."))


def lessons(i):
    # A fixed request is reused across all continuation opportunities
    # on one response. No extra labels are embedded in the string.
    avoid=set(sum(TRANSFER,())+sum(r.old.HELD,())+sum(r.TRIALS,())+ASK+(BLIND[0],FRESH_ASK[0]))
    avoid.update(q[0]for q in REQUEST)
    rng=Random(SALT+i)
    for j,(_,short,body,where,_,more)in enumerate(r.courses(i)):
        full=r.question(rng,r.LONG,avoid)
        prompts=short+(full,)
        assert not (set(prompts+(more[0],))&avoid)
        yield prompts,body,where,more


def transfer(i):
    rng=Random(SALT+10+i)
    names=["".join(t).capitalize()for t in product(("mi","ce","fu","de","vi","ly","ho","ju"),
              ("de","si","le","na","pe","zu","ri","mi"),("ll","tt","nn","st"))]
    rng.shuffle(names)
    prior={s[2][0]for s in r.extra(i)}|{s[2][0]for s in r.old.deck(i,True)}|set(r.NAMES)
    assert len(set(names))==256 and not (prior&set(names))
    order=list(range(256))
    rng.shuffle(order)
    for j,s in enumerate(names):
        row=order[j]
        odd=sum(row//(4**n)for n in range(4))%2
        job=rng.choice(JOBS)[0]
        head=s+(" the "if not odd else (" an "if job[0]in "aeiou"else " a "))+job
        line=head+" "+rng.choice(("took the long way home","was first to see the fire",
                            "noticed how quiet it was","saw something strange in the water"))+"."
        body=line+" Nobody could hear them yet. Clouds began to gather. They had to warn the village."
        # Full Cartesian product. Do not give any phrase a unique article.
        choices=[row//(4**n)%4 for n in range(4)]
        prompts=tuple(options[z]for options,z in zip(TRANSFER,choices,strict=True))
        yield prompts,body,(s,head,line),None
