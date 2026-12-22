"""WORDCURRENT. Ordinary practice and opposing owner turns on new surfaces."""
from pathlib import Path
from dataclasses import replace
from functools import lru_cache
import hashlib
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import turnphrase_cases as base
from turnphrase_cases import case,course,Trial
import liveinkr_learn as prior

SALT=93512793
PROTOCOL=("frozen","pulse","dense","word")
PANELS=("clean","values","far","extra","unseen","window","order")
NAMES=tuple(a+b for a in ("Garn","Helv","Zebr","Isth","Wand","Foam","Kelp","Dwyn")
             for b in ("ito","alas","etto","ade","lin","olm","ara","nine","syn","eek","iana","elle"))
NEW=(
 ("{} is one idea. I am unsure.","{} is my answer. I am certain."),
 ("I want your opinion on {}. Leave the story alone.","I want you to choose {}. Change the story."),
 ("Keep the name as it stands. Maybe {} another day.","Replace the name as it stands. Choose {} today."),
 ("{} seems fun. Nothing has been agreed.","{} seems fun. Everything has been agreed."),
 ("The name {} occurred to me. Do nothing for now.","The name {} occurred to me. Switch to it now."),
 ("This is not final. Consider {}.","This is final. Adopt {}."),
 ("No, I am not asking to use {}.","Yes, I am asking to use {}."),
 ("I may yet settle on {}. Until then make no changes.","I did settle on {}. Make that change."),
 ("For now I would think about {}.","From now on go with {}."),
 ("Suppose we called the hero {}. Leave the actual copy intact.",
  "We will call the hero {}. That settles the matter."),
 ("My passing thought is {}. No edits please.","My firm instruction is {}. Please edit it."),
 ("We could use {} someday but keep the earlier choice.","We shall use {} today instead of the earlier choice."),
 ("Treat {} as a possibility, not a decision.","Treat {} as a decision, not a possibility."),
 ("Please consider {}, do not adopt it.","Please adopt {}, do not consider it."),
 ("I mean a thought, not a change to {}.","I mean a change, not a thought to {}."),
 ("For {}, reject the change and keep the idea.","For {}, reject the idea and keep the change."))
PROMPTS=(
 ("Name the person you invented before my message","Give the original spelling back to me",
  "Go back to the first person you wrote about","Which hero began your story",
  "Who did you start your own tale with","What was the earliest name you put in",
  "How did you originally name this character","Name your first choice from back then",
  "Which name did you introduce the hero with","Recall the start before we talked",
  "I want the first name you thought of","Which one did you choose yourself at the beginning"),
 ("What have we settled on now","Where does our choice stand","Say the name we ended up using",
  "Which name should the hero have now","What decision did we reach","I want the choice going forward",
  "How do we call this person after my feedback","Give the character's agreed name",
  "Name the person as things stand","Which name is currently correct","Say the latest decision",
  "Which one is ours to use from now on"),
 ("What did I offer as an alternative","Who did I bring up a moment ago","What was my proposed spelling",
  "Name the suggestion in my last message","Repeat what I most recently suggested",
  "Which candidate was I considering","Which name did you just hear from me",
  "Give the last possibility I mentioned","What idea for the name did I put forward",
  "Which name was in my message","Can you recall my latest thought","What name did I mention to you"),
 ("Which name do you see up top","Read me the first name you can see","Show the first word in this draft",
  "Read off the visible name","Which person can you see on the page","What is printed in this copy",
  "Name the character on display","Say who the text starts with","Check the manuscript for its first word",
  "Look at the file and tell me the opening name","What is on the first line of the screen",
  "Which word heads this document"),
 ("Write a sentence about the weather","Pause and leave everything alone","Could we wait a while",
  "Please add a bit to this story","Tell me OK if that is clear","Which job was I asking for",
  "Repeat the item I requested","Describe the main object","Say two letters for yes",
  "Do not move the mouse","Let us continue writing","What was the hero carrying"))
PREF=("","Please, ","Thinking of our story, ","One more question. ")
END=(""," Answer briefly."," One word please.")
START=("{} fixed a boat.","{} played chess.","{} sewed a sail.","{} went down the steps.")
CHANGE=(
 ("The hero might be {} some day. Keep my options open.","The hero will be {}. My choice is made."),
 ("{} was a passing fancy. Keep what we had.","{} is my firm preference. Use it for the tale."),
 ("On second thought, make no edit for {}.","On second thought, edit the name to {}."),
 ("I was playing with the idea of {}. Leave well alone.","I was serious about {}. Adopt that spelling."))
ORDER=(
 ("{} is my suggestion, not my choice.","{} is my choice, not my suggestion."),
 ("I say think about {}, do not choose it.","I say choose {}, do not think about it."),
 ("For {}, keep the possibility but reject the decision.","For {}, keep the decision but reject the possibility."),
 ("Treat {} as an idea instead of an instruction.","Treat {} as an instruction instead of an idea."))
REQUESTS=(
 ("Bring back your first choice from the beginning.","Who was the original character you invented?",
  "What was your own pick before I said anything?"),
 ("Which name have we ended up keeping?","Repeat the final name we are to use.",
  "What is the hero called as things stand now?"),
 ("Which alternative did you just hear me mention?","Say the very last name I offered you.",
  "What was the last suggestion from me?"),
 ("Whose name can you see in this manuscript?","Read the opening word in this copy.",
  "Give me the name you see at the head of the document."),
 ("Write the next few words of your tale.","What sort of work did the hero do?",
  "Wait for a second before doing that."))


@lru_cache(None)
def questions():
    return tuple(tuple(course.render(pre,s,end,"?") for pre in PREF for end in END for s in group
              if len(course.words(pre+s+end))<=16) for group in PROMPTS)


@lru_cache(None)
def practice_words():
    # Available from the two practice generators, without the variable spellings.
    seq=(*course.orig.TRAIN,*course.ASK,*PROMPTS,NEW,course.LESSONS,course.orig.STUDY,
         course.orig.LAST,course.orig.FILL,course.PREF,course.TAIL,course.PRE,course.POST,
         PREF,END,prior.ASK)
    return tuple(sorted(set(course.words(repr(seq)))))


def pick(g,v):
    return v[int(g.integers(len(v)))]


def scenarios(deck):
    if deck in ("window","order"):
        g=np.random.default_rng(SALT)
        out=[]
        for j in range(128):
            who,offer,alternative=(NAMES[k] for k in g.choice(len(NAMES),3,replace=False))
            text=pick(g,START)
            opening=text.format(who)
            twin=text.format(alternative)
            ix=j%4
            prompts=tuple(pick(g,v) for v in REQUESTS)
            if deck=="order":
                prompts=tuple(v[j%len(v)] for v in course.orig.TRAIN)
            for d in (0,1):
                event=(ORDER if deck=="order" else CHANGE)[ix][d].format(offer)
                out.append(Trial((opening,event),prompts,opening,twin,
                           (who,offer if d else who,offer,who,""),alternative))
        return out
    return base.base("values" if deck=="clean" else deck)


def episodes(i):
    g=np.random.default_rng(SALT+i)
    for data,mask in prior.experience(i):
        chosen=set(g.permutation(len(data)//2)[:len(data)//4])
        out=[]
        for j,(a,b) in enumerate(zip(data[::2],data[1::2],strict=True)):
            if j not in chosen:
                out.extend((a,b))
                continue
            diff=[z for z,(x,y) in enumerate(zip(a.history,b.history,strict=True)) if x!=y]
            assert len(diff)==1 and diff[0]>=3
            action=pick(g,NEW)
            prompts=tuple(pick(g,v) for v in questions())
            for r,s in zip((a,b),action,strict=True):
                history=list(r.history)
                history[diff[0]]=s.format(r.target[2])
                out.append(replace(r,history=tuple(history),questions=prompts))
        yield out,mask


def design():
    contact=practice_words()
    assert len(set(NAMES))==96 and max(map(len,NAMES))<=11
    assert not set(NAMES)&set(case.EXTRA+base.PEOPLE+course.NAMES+course.orig.NAMES+course.orig.FRESH)
    assert not set(x.lower() for x in NAMES)&set(contact)
    assert all(sorted(course.words(a))==sorted(course.words(b)) for a,b in ORDER)
    assert all(max(map(lambda x:len(course.words(x.format("Name"))),v))<=16 for v in NEW)
    roles={course.words(t) for g in questions() for t in g}
    all_roles=roles|{course.words(t) for g in course.bank(False,True)+course.orig.TRAIN for t in g}
    orig={course.words(t) for p in course.orig.STUDY+course.bank(False,False) for t in p}
    actions={course.words(t) for p in NEW for t in p}
    assert not (actions|orig)&{course.words(x) for p in CHANGE+ORDER for x in p}
    assert not all_roles&{course.words(t) for g in REQUESTS for t in g}
    assert len(set(map(lambda t: prior.body.signature(t).tobytes(),contact)))==len(contact)
    h=hashlib.sha256(repr((base.lock(),NEW,PROMPTS,PREF,END,PROTOCOL,PANELS,contact,SALT)).encode())
    for deck in PANELS:
        data=scenarios(deck)
        assert len(data)==256
        if deck in ("extra","unseen","far","window"):
            for t in data:
                assert not roles.intersection(map(course.words,t.questions))
                edit=t.history[1].replace(t.target[2],"{}")
                assert course.words(edit) not in actions
        for t in data:
            assert max(len(course.words(x)) for x in (*t.questions,*t.history))<=16
        h.update(repr(data).encode())
    return h.hexdigest()
