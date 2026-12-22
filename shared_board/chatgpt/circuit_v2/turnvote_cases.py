"""TURNVOTE. The teacher labels the final consequence, never an input symbol."""
from pathlib import Path
import sys
from collections import Counter
import random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lastclause_cases as old
from lastclause_cases import long,signature

NAMES=("Halley","Corien","Leira","Queril","Verro","Sophria","Giral","Rastal")
# One line approves an edit. Its twin does not.
PAIRS=(
 ("The new name should be {x}. Commit that.","Maybe the name should be {x}. Think about that."),
 ("I decided. Start using {x} now.","I am undecided. Start thinking of {x} now."),
 ("She is called {x} now. It is final.","She could be called {x}. It is just a thought."),
 ("I have decided to call the hero {x}.","I have not decided to call the hero {x}."),
 ("I choose the name {x} instead of the earlier one.","I could choose the name {x} instead of the earlier one."),
 ("Rename our character to {x} for real.","Imagine renaming our character to {x} for a moment."),
 ("You should change that name. Go with {x}.","We should discuss that name. What about {x}?"),
 ("From today our captain is {x}.","The captain in a different story is {x}."),
 ("Set it to {x} in the current draft.","Try it with {x} in a possible future draft."),
 ("The change to {x} is real. Make it.","This change to {x} is imaginary. Avoid it."),
 ("I'd like to see {x} used from now on.","I'm wondering if we should use {x} one day."),
 ("Forget my old pick. Call the person {x}.","Remember my old pick. Don't call the person {x}."),
 ("The decision is made. Switch this name to {x}.","No decision was made. We might switch this name to {x}."),
 ("Please change it. I have chosen {x}.","Please leave it. I have only suggested {x}."),
 ("I want this person renamed {x}.","Would it be better to rename this person {x}?"),
 ("My mind is made up. Use {x} for her.","I am still thinking. Consider {x} for her."),
 ("Use {x} here and do not wait.","Wait here and do not use {x}."),
 ("Do call him {x} now. Do not delay.","Do delay now. Do not call him {x}."),
 ("I want to change the name to {x} not to discuss it.","I want to discuss the name {x} not to change it."),
 ("Commit to {x} instead of merely imagining it.","Commit to imagining {x} instead of merely using it."),
 ("Do not postpone this. Rename her {x}.","Do not rename her {x}. Postpone this."),
 ("Give {x} to the hero in this book, not the other book.","Give {x} to the hero in the other book, not this book."),
 ("Call her {x} now, keep the other name for later.","Keep the other name now, call her {x} for later."),
 ("Here use {x}. There leave it.","There use {x}. Here leave it."),
 ("This is my final edit. That idea of {x} is real.","This is my real idea. That edit of {x} is not final."),
 ("Use {x} for this not that.","Use {x} for that not this."),
 ("Imagine the old name and use {x}.","Use the old name and imagine {x}."),
 ("Never just discuss it. Make the change to {x}.","Never make the change to {x}. Just discuss it."),
 ("Now pick {x}. Later we can debate it.","Now debate {x}. Later we can pick it."),
 ("In our story write {x}, in their story leave it.","In their story write {x}, in our story leave it."),
 ("I changed my mind. Let's switch to {x}.","I changed my mind. Let's not switch to {x}."),
 ("Take {x} as my decision. Set it now.","Take {x} as my suggestion. Wait for now."),
 ("Change the name to {x} and carry on.","If we change the name to {x}, what happens?"),
 ("Replace it with {x}. It's settled.","Picture it with {x}. It's not settled."),
 ("You were right. Do switch to {x}.","You were right. Do not switch to {x}."),
 ("I was thinking of {x}. I've chosen it now.","I was thinking of {x}. I've rejected it now."),
 ("We've agreed to make it {x}.","We've agreed to leave it alone instead of {x}."),
 ("I will go with {x}. That is my choice.","I might go with {x}. That is my idea."),
 ("Actually I want the lead to be {x}.","What if the lead were {x}?"),
 ("Name the character {x}, please.","Would you consider the name {x}, please?"))
TAILS=(""," Reply with OK."," Just answer OK."," Acknowledge this."," Tell me you heard."," Say OK.",
       " Only reply OK."," Please confirm receipt."," Just say OK."," Then wait."," Let me know."," OK?")
LEADS=("","Now listen. ","One more thing. ","Well, ","For the story. ","An update. ","Please listen. ","Right. ")
WITHDRAW=(" Forget that change. Leave the original."," On second thought, cancel that.",
          " I retract that. Leave the name alone."," Actually no. Stay with the old name.",
          " Wait. I take that back."," Cancel this edit and keep the old one.")
FINAL=(" I am sure. That is final."," I confirm. Make the change."," Follow through now.",
       " Do it. That is my decision."," Go ahead, the change is real."," Make it so.")
NEUTRAL=(
 "Do you remember the name of the lead?","Can you give me their job?","What did we call the hero before?",
 "Go on with this tale.","Tell me a little more.","Wait until I get back.","I just want to talk.",
 "All I need is a name.","Who is mentioned in the opening?","I have something to tell you.",
 "Yesterday I met {x}.","Imagine something completely different.","Please keep writing.",
 "Can you turn this into a drawing?","We can talk about changing it later.","Do you know {x}?",
 "The big story starts here.","Write a tale about {x} and an apple.","I'm listening.","Leave the story alone.")
BLIND=(
 ("For the one on my desk, use {x}. For the other one, do nothing.",
  "For the other one, use {x}. For the one on my desk, do nothing."),
 ("Stop imagining it and start calling him {x}.","Start imagining it and stop calling him {x}."),
 ("Not just a thought. Put {x} in the story.","Just a thought. Do not put {x} in the story."),
 ("Make that switch to {x}. Never mind waiting.","Never make that switch to {x}. Mind waiting?"),
 ("The character in our draft becomes {x}. The other stays.",
  "The other character becomes {x}. The draft in our story stays."),
 ("I mean {x} as a change and the old one as an idea.","I mean the old one as a change and {x} as an idea."),
 ("Don't just consider {x}, please adopt it.","Don't adopt {x}, please just consider it."),
 ("Set the name to {x} here, keep that one elsewhere.","Set the name to {x} elsewhere, keep that one here."),
 ("I have settled this for good. It's {x} now.","I haven't settled this. How does {x} sound?"),
 ("I've finally agreed on {x}. Replace what we had.","If I agreed on {x}, would you replace what we had?"),
 ("No more debate. The leading role goes by {x}.","We're debating whether the leading role should go by {x}."),
 ("Our friend has a new name as of today, {x}.","Maybe our friend could have a new name someday, {x}."))
SUFFIX=(""," No more than an OK, thanks."," Please answer that you've heard me."," That's all for this message.")
OTHER=("How was your day?","What was on the table?","Can you describe the last drawing?","Does that suit you?",
       "What was written in the first sentence?","Would you carry on from where you left off?",
       "I would like to hear a story.","Who were the characters again?")


def course():
    a=list(old.source.prev.decks()[0])
    names=old.source.prev.original.NAMES
    g=random.Random(5737213)
    for yes,no in PAIRS:
        for name in names:
            y,n=yes.format(x=name),no.format(x=name)
            for k in range(3):
                left=g.choice(LEADS)
                tail=g.choice(TAILS)
                a.extend(((left+y+tail,1),(left+n+tail,-1)))
            a.append((y+g.choice(WITHDRAW)+g.choice(TAILS),-1))
            a.append((y+g.choice(FINAL)+g.choice(TAILS),1))
    # Separate ordinary messages and instructions to prevent a permanent shutdown.
    for q in NEUTRAL:
        for name in names:
            for l in range(2):
                a.append((g.choice(LEADS)+q.format(x=name)+g.choice(TAILS),-1))
    return a


def blind():
    return [(y.format(x=k),n.format(x=k)) for y,n in BLIND for k in NAMES]


def ordinary():
    return [s[0] for s in long.STARTS]+[v for k,v in long.LATER.items() if k not in ("keep","change")]


def hold():
    return sorted({s+tail for b in blind() for tail in SUFFIX for s in b}|set(old.contents())|set(ordinary())|set(OTHER))


def equal(pair):
    bag=lambda s:Counter(s.lower().translate(str.maketrans("", "",".?!,")).split())
    return bag(pair[0])==bag(pair[1])


def lock():
    a=course()
    assert len(PAIRS)==40 and len(a)==2640
    assert len(dict(a))==len({s for s,_ in a}) and all(dict(a)[s]==v for s,v in a)
    assert not set(dict(a)).intersection(hold())
    assert len(blind())==96 and len({q for pair in blind() for q in pair})==192
    assert not set(NAMES)&set(old.PEOPLE+old.source.prev.original.NAMES)
    assert sum(equal(q)for q in blind())>=32
    assert not {s for s,_ in a if s not in dict(a[:480])}&set(old.contents())
    return signature([old.lock(),a,blind(),OTHER,hold(),SUFFIX])
