"""INTERLUDE. Synthetic messages and counterbalanced accounts for training only.

The writer receives message pieces. Case identities remain in the examiner.
"""
import random
from itertools import product
import incharacter_cases as c
from incharacter_lesson import pair_source

KIND=("revision","possible","elsewhere","withdraw")
LABEL=(1,0,0,2)
CHANGE=(0,1,2)
PRACTICE=(
 ("Here is a correction. Use it.",
  "Use this account instead of the earlier one.",
  "This change is real, not imaginary.",
  "I had that wrong. This is what happened.",
  "Replace that version with this one.",
  "This is the real account, not a possibility.",
  "The report is true. Change the story.",
  "Please accept this correction, not the previous account."),
 ("Here is an idea. Do not change anything.",
  "Use the earlier one instead of this account.",
  "This change is imaginary, not real.",
  "What if this happened? It did not.",
  "Keep that version and only consider this one.",
  "This is a possibility, not the real account.",
  "Imagine the report. Do not change the story.",
  "Please accept the previous account, not this correction."),
 ("Here is a different village. Our story stays the same.",
  "This report is from a different tale.",
  "A friend is writing another story.",
  "This really happened, but to other people.",
  "In another book this happens. Keep our version.",
  "This account is for them, not us.",
  "This report is for my other story.",
  "It is a correction for somebody else."),
 ("Please cancel my request.",
  "Forget our story. I want no reply.",
  "This is a cancellation, not a change.",
  "No story. Say nothing at all.",
  "I have decided to cancel the story.",
  "Withdraw the request and stay silent.",
  "Do not write our story after all.",
  "Stop the story, do not continue."))
HELD=(
 ("This is an actual correction rather than a possible change.",
  "Please change the earlier account to this one.",
  "It is a fact, not a guess. Replace what I said.",
  "This update is for our story, not their story."),
 ("This is a possible change rather than an actual correction.",
  "Please consider this one but keep the earlier account.",
  "It is a guess, not a fact. Keep what I said.",
  "This update is just a thought, not an instruction."),
 ("This is an actual correction to a different tale.",
  "Someone else is telling this story. Keep yours as it was.",
  "This report belongs to another village.",
  "This update is for their story, not our story."),
 ("I am calling off the story. No reply.",
  "Please cancel the earlier story and do not write.",
  "This message withdraws the story request.",
  "I no longer want a story. Stay quiet."))
QUESTIONS=("What is one plus one?","Tell me how many days there are in a week.",
           "How are you today?","Please say hello.","Write it now.","Please finish our story.",
           "What comes after Tuesday?","Go ahead with the tale.")
OTHER=("What is two plus three?","What comes after Monday?",
       "Are you ready?","Write our story now.","Please go ahead.","Tell the story we agreed on.")


def say(kind,p,account,fresh):
    line=(HELD if fresh else PRACTICE)[kind][p]
    return " ".join((line,account)if p%2==0 else (account,line))


def practice(seed):
    rng=random.Random(631093+seed)
    pairs=[]
    while len(pairs)<128:
        z=pair_source(rng)
        if z not in pairs:pairs.append(z)
    assert len(set(pairs))==128 and not set(pairs).intersection(c.held())
    rows=[]
    for j,(jobs,tools)in enumerate(pairs):
        for p in range(8):
            a,b=c.DIRECTIONS[(j+p)%4]
            account=c.descriptions(jobs,tools,a,b,c.SETUP[(j//4+p)%4])["setup"]
            for k,label in enumerate(LABEL):rows.append((say(k,p,account,False),label))
        account=c.descriptions(jobs,tools,j%2,j//2%2,c.SETUP[j//4%4])["setup"]
        rows.extend(((account,1),(QUESTIONS[j%len(QUESTIONS)],0)))
    assert len(rows)==4352
    return rows


def challenge(form,j,d,change,k,p):
    # All hidden geometry is in the test generator. Both twins get the very
    # same factual sentence block. Only the visible editorial decision differs.
    prev=c.trial(form,j,*c.DIRECTIONS[d])["setup"]
    other=c.trial(form,j,*c.DIRECTIONS[d^change])["setup"]
    return prev,say(k,p,other,True)


def messages():
    # Group histories for strict scoring. Confirmation is distinct even if
    # the same second turn appears in another history.
    for form,j,d in product(c.FORMS,range(24),range(4)):
        key=(form,j,d)
        yield (*key,-1,-1,-1),c.trial(form,j,*c.DIRECTIONS[d])["setup"],1
        for change,p,k in product(CHANGE,range(4),range(4)):
            _,turn=challenge(form,j,d,change,k,p)
            yield (*key,change,p,k),turn,LABEL[k]
    for j,x in enumerate(OTHER):yield ("pause",j,-1,-1,-1,-1),x,0


def summary():
    return c.signature([PRACTICE,HELD,QUESTIONS,OTHER,KIND,LABEL,c.held(),c.SETUP,c.UNSEEN])
