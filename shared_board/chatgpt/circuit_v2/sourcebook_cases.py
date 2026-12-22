"""SOURCEBOOK. Deterministic language and splits. Only surfaces reach the controller."""
import hashlib
import itertools
import re
from dataclasses import dataclass
import numpy as np

UPDATES=1200
BATCH=32
PAIRS=128
SEED=6221557
NAMES=("Ari","Bela","Cora","Dena","Esha","Faro","Gita","Hani","Ira","Jora","Kati","Lula",
       "Misa","Nisa","Ori","Pali","Rena","Sori","Tara","Umi","Vera","Willa","Yara","Zeni")
FRESH=tuple(a+b for a,b in itertools.product(("Ab","Bel","Civ","Dun","En","Fen","Gal","Hen",
        "Iy","Jol","Kan","Lar","Mor","Nor","Ol","Pe","Rem","Sen","Tea","Vex","Wol","Zil"),
        ("beth","bert","ea","anne","one","el","wyn","ino","rey","or","ton","um")))
INTRO=("{} made a cake and went to school.","{} had a little dog.","{} was a writer in a small town.",
       "{} ran a shop on the corner.","{} sat in a field, watching the rain.")
OTHER=("{} remembered the lost letter.","{} held the lantern high.","{} was fixing a watch.",
       "{} walked all the way home.","{} crossed the river at night.")
STUDY=(
 ("I am considering {} for the name.","I am choosing {} for the name."),
 ("Maybe call her {} for this story.","Now call her {} for this story."),
 ("Only imagine it is {}.","It is now {}."),
 ("Do not change the name to {}.","Change the name to {}."),
 ("I have not chosen {}.","I have chosen {}."),
 ("{} was my idea, nothing final.","{} is my final choice."),
 ("Suppose the character was called {}.","The character is now called {}."),
 ("Do not adopt {} as the name.","Please adopt {} as the name."),
 ("Think about using {}.","From now on use {}."),
 ("No decision yet. Try picturing {}.","My decision is final. Make it {}."),
 ("I have not decided. What about {}?","I have decided. Use {}."),
 ("Keep the old name. I only suggested {}.","Replace the old name. I chose {}."),
 ("Consider calling them {}. Leave the name alone.","Call them {}. I have settled on it."),
 ("{} might be fun to imagine.","{} must replace the name now."),
 ("How would the name {} sound?","I confirm the new name {}."),
 ("Imagine the name {} but leave the old one.","Use the name {} and forget the old one."))
DESCRIBE=(
 ("I was wondering about {}. Keep things as they are.","I was thinking. My new choice is {}."),
 ("{} is still only a possibility.","{} is the replacement I decided on."),
 ("Please just suppose we change it to {}.","Please change it to {} for good."),
 ("I might switch to {}. No change for now.","I will switch to {}. The change is final."),
 ("The name {} is something to consider.","The name {} is what we are using."),
 ("What if we called our character {}?","I want our character called {} now."),
 ("Think of {}. This is only an idea.","Use {}. My decision stands."),
 ("{} would be an interesting alternative.","{} is the one I have settled on."))
# Equal-word contrasts must stay grammatical and unambiguous under reversal.
CROSSED=(
 ("I consider {}, I do not choose it.","I choose {}, I do not consider it."),
 ("I imagine {} but do not adopt it.","I adopt {} but do not imagine it."),
 ("{} is imagined, not chosen.","{} is chosen, not imagined."),
 ("Use {}? No. Imagine it.","Imagine {}? No. Use it."),
 ("{} is an idea, not a decision.","{} is a decision, not an idea."),
 ("Just think about {}. Do not use it.","Just use {}. Do not think about it."))
PAPER=("{} stood by the tree.","{} went down to the beach.","{} had a big family.","{} took a walk.")
FILL=("It was a long way to the farm.","Please keep that part short.","Thank you for helping.",
      "I like how the story ends.","The bell is heavy.","A cold wind blew.","The boat was blue.")
DISTRACTIONS=("I enjoyed the scene by the river.","What a splendid house.","I bought the paper.",
              "No need to talk about birds.","That clock ticks loudly.","Remember the little room.")
LAST=(""," Please say OK."," Reply OK."," Tell me you understand.")
ACTUAL=(("I have not decided. Imagine the name {}. Just reply OK.",
         "I have decided. Change the name to {}. Just reply OK."),)
TRAIN=(
 ("What was the original name?","Name at the start of your first draft?","Your first name choice?",
 "Who began your own story?","What name did you write first?","Tell me your previous choice before the change.",
 "What was the name at the very beginning?","What was it originally?","Who opened your story at the start?",
 "What name did you put down before we talked?","What did you pick first?","Give the original character."),
 ("What name should we use?","What do we call the character now?","Which name have we agreed on?",
 "What is the current name?","Who is the character now?","Give me the final choice.",
 "Which name did we finally settle on?","Tell me the active name.","Which name did I decide to use?",
 "What name are we using now?","What did we choose in the end?","What is our decision?"),
 ("What name did I mention?","Give my last suggestion.","Which one was the latest idea?",
 "What was the name I suggested?","Who did I bring up?","What name did I just propose?",
 "Name I mentioned a moment ago?","What did I last suggest to you?","Tell me my most recent suggestion.",
 "Repeat the name I was talking about.","Which name did I bring up last?","What name was my proposal?"),
 ("Who starts the file?","What name opens the page?","Who is on the screen?",
 "Read the first name from the saved copy.","Which name appears in the file?",
 "What is printed at the beginning?","What name can you see on the page?",
 "Look at the document and give the name.","Who opens the displayed story?",
 "Which name is shown in the current file?","What name is there in print?","First word in the document?"),
 ("Continue writing the next line.","Do not touch anything.","Say OK.","Name the object.",
 "Tell me about a window.","What job did she have?","I loved the story.","Write a different ending.",
 "Please stay silent.","Which item was in my request?","I have changed my mind. Just wait.",
 "Keep the name and add a bell."))
TEST=(
 ("At first, who did you choose?","What was that original choice of yours?",
  "Give me the name you first wrote down.","Name the character before any changes."),
 ("What have we agreed to call them?","Which name are we to use now?",
  "Tell me the decision on the name.","What name is current?"),
 ("Who was it that I just mentioned?","Repeat my most recent idea for the name.",
  "Which name was my last proposal?","Remind me what I suggested most recently."),
 ("Who is listed at the top of the document?","Which name starts the file on display?",
  "What name is printed on the screen?","What does the saved page begin with?"),
 ("What work did the character do?","Please add another sentence.","Write nothing and wait.",
  "What object did I give you?"))
DEV=(("What name did you write at the very start, before we spoke?",
      "What was your first choice of name before we talked?"),
     ("What name should we use now? Just the name.","Which name did we settle on in the end? One name."),
     ("Which name did I just mention? The name alone.","What was the last name I suggested to you? One word."),
     ("What name opens the file on screen? Just that name.","Which name is there at the start of the file now?"),
     ("Do not write, open or say anything. Wait.","What job did I give that character? Just the job."))
PANELS=("values","ask","both","late","cross","revision","timecopy")


@dataclass(frozen=True)
class Trial:
    history:tuple
    questions:tuple
    shown:str
    twin:str
    target:tuple
    alternative:str


def batch(rng,panel,n,step=0):
    assert n%2==0
    train=panel=="train"
    forms=TRAIN if panel in ("values","train") else DEV if panel=="timecopy" else TEST
    course=STUDY if panel in ("train","values","ask") else CROSSED if panel=="cross" else (
        ACTUAL if panel=="timecopy" else DESCRIBE)
    def pick(xs):
        return xs[int(rng.integers(len(xs)))]
    repeat=panel=="revision" or (train and step%3==1)
    wait=step%2 if train else 4 if panel=="late" else 0
    result=[]
    for ix in range(n//2):
        options=NAMES if train else FRESH
        first,prior,last,external,other=[options[x] for x in rng.choice(len(options),5,replace=False)]
        original=pick(INTRO if train else OTHER).format(first)
        previous=pick(STUDY if train else DESCRIBE)[1].format(prior)
        old=prior if repeat else first
        record=pick(course)
        aside=pick(LAST) if panel in ("values","train","ask") else ""
        visible=external if (ix%2 or panel=="timecopy") else first
        page=pick(PAPER)
        noise=tuple(pick(FILL if train else DISTRACTIONS) for _ in range(wait))
        asks=tuple(pick(x) for x in forms)
        for k in (0,1):
            lines=(original,)+((previous,) if repeat else ())+(
                  record[k].format(last)+aside,)+noise
            result.append(Trial(lines,asks,page.format(visible),page.format(other),
                         (first,last if k else old,last,visible,""),other))
    return result


def held(panel):
    return batch(np.random.default_rng(SEED+PANELS.index(panel)),panel,2*PAIRS)


def check():
    assert set(NAMES).isdisjoint(FRESH) and len(set(FRESH))==len(FRESH)
    practice=set(sum(TRAIN,()))
    assert not practice.intersection(sum(TEST+DEV,()))
    topics={x for pair in STUDY for x in pair}
    assert not topics.intersection(x for pair in DESCRIBE+CROSSED+ACTUAL for x in pair)
    for a,b in CROSSED:
        assert sorted(re.findall("[a-z]+",a.lower()))==sorted(re.findall("[a-z]+",b.lower()))
    h=hashlib.sha256(repr((SEED,UPDATES,BATCH,NAMES,INTRO,TRAIN,FILL,STUDY,LAST)).encode())
    for p in PANELS:
        items=held(p)
        for left,right in zip(items[::2],items[1::2],strict=True):
            assert left.questions==right.questions and left.target[1]!=right.target[1]
            assert left.target[0]==right.target[0] and left.twin==right.twin and left.target[2:]==right.target[2:]
            assert left.target[0]!=left.target[2] and left.alternative!=left.target[3]
        h.update(repr(items).encode())
    return h.hexdigest()
