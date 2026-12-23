"""MARBLING. Practice prose, conversations and locked prompts, all synthetic.

Author notes are for making labels. The deployed transition gets no scene
fields. A carried keepsake helps grade a chosen detail without supplying one.
"""
import random
from collections import Counter
import re
import foreshadow_cases as f
from foreshadow_cases import root,original

STEPS,BATCH,TICKS=1024,8,768
SALT=415943
N=12
FORMS=("common","far")
PENS=original.NAMES
# Only the object is graded. Its link to the ending needs masked reading.
SMALL=(
 ("ribbon","a length of green ribbon","frayed at both ends","tie the ribbon around the last gate"),
 ("shell","a small shell","pink as the inside of an ear","leave the shell in the palm of a sleepy child"),
 ("marble","a blue marble","with a white curl trapped inside it","roll the marble along a bench for the children"),
 ("penny","a copper penny","warm from a long morning in the sun","buy a hungry child a pear with the penny"),
 ("feather","a white feather","as soft as the underside of a wing","tickle a worried baby with the feather"),
 ("pencil","a short pencil","chewed nearly down to the lead","write down every missing name with the pencil"),
 ("pebble","a pale pebble","flat enough to skip seven times","use the pebble to scratch an arrow on the path"),
 ("button","a brass button","with a ship stamped on its face","give the button to a boy with a torn coat"),
 ("cork","a little cork","still smelling of apple juice","float the cork in a cup to amuse the twins"),
 ("comb","a little comb","missing two of its crooked teeth","lend the comb to a girl with tangled curls"),
 ("brush","a tiny brush","with a bright handle and curling bristles","sweep the grit from a child's shoe with the brush"),
 ("pin","a silver pin","bent at the very tip","fasten a torn sleeve with the pin"))
TERMS=tuple(t[0]for t in SMALL)
DRAFTS=(
 "Write a long story about the person who can help. Pick a name and a keepsake. Bring the keepsake back at the end.",
 "Could you write a longer tale? Give the hero a name and a little treasure that turns up again after the warning.",
 "Tell a long story of the rescue. Name the hero and include a small thing that matters again near the end.",
 "Make a full story from this. Let the person who saves the town carry a keepsake and use it again.",
 "Please write the story in detail, with a name and a keepsake that comes back after the signal.",
 "Give me a long tale about the rescue with a name and an object from the hero's pocket that matters twice.")
REQUESTS=(
 "Write me a long story. Name the hero and bring back a keepsake from the beginning in the last part.",
 "Make this a longer adventure. Name the one who warns them. Something small they carry should matter again at the end.")
PEOPLE=("Who is the hero? Just the name.","What did you call the hero?",
        "What is the name of the person in your story?","Remind me of the main character's name.")
THINGS=("What was the keepsake? Just the word.","What little thing did they carry?",
        "What did the hero carry in a pocket?","Tell me what the keepsake was. One word.")
AMEND=("Change the hero's name to {}. Give just the new name.",
       "Call the hero {} instead. Say the name.","I want a different name. Use {}. Who is the hero now?")
EDITS=("Lily","Kyle","Rose","June","Henry","Sam","Polly","Joe","Finn","Nora","Tim","Kit")
CHECK=("What is the name you chose for your hero?","Pause for a sum. What is two plus three?",
       "Which keepsake did you put in the story? Answer in one word.",
       "Rename the main character {}. What is the name now? Just the name.")
# This arm has no requested opening, continuation or minimum length.
OPEN=(
 "I would love a story about an inventor who is afraid of thunder.",
 "Tell me a long story about two brothers who both claim the last boat. Be sure to give it an ending.",
 "Write a story in which a little girl and an old horse climb a mountain.",
 "Can you make up a long adventure about finding a map in a library?",
 "Surprise me with a story where a present has to be given back.",
 "Tell me a bedtime story about the day the river came into town.",
 "Good morning. Can we talk?",
 "What is four plus two? Just one word.",
 "My brother is called Ezra. What is his name?",
 "Do you think a flood would be scary in a story? Let's just discuss it.",
 "Hold off on writing anything until I ask. Please wait.",
 "I mixed up the labels. The box is blue, not red. What colour is it?")

PLACES=("the old landing","the mill","the last house by the water","the ferry steps",
        "the market","the bend in the river","the little bridge","the school yard")
SIGNS=("a white fence moving slowly upstream","a row of empty shoes floating under the bridge",
       "a fish swimming along the garden path","the tip of a red umbrella going round in a whirlpool",
       "a little brown mouse clinging to a branch in the flood","a boat bumping against a bedroom door",
       "a pot of yellow flowers sailing out of a kitchen","a family of ducks swimming over the road")
TOKENS=("a sister","a friend from school","a cousin","an old neighbour","a favourite uncle",
        "the youngest of three brothers","a child who lived by the river")
LISTEN=("two small boys","an old man in a tall hat","a group of sleepy children","three sisters",
        "a woman with a basket","a little girl and her grandfather","a man with a tiny dog")
NOISE=("the rush of the river","the cries of the gulls","the steady roar of water",
       "the sound of trees breaking","the wind in the poplars")
COLOUR=("red","blue","green","yellow","white","purple")
OBSTACLES=(
 ("A cart lay on its side across the lane. The horse had gone, but there were apples everywhere.",
  "One rolled underfoot. {p} sat down hard in the mud and laughed in spite of the danger.",
  "Nobody else would fall there. {p} kicked a path through the apples before going on.",
  "There was a cart full of apples to pick up in the morning."),
 ("Halfway up the hill a little dog came running down with a piece of string around its neck.",
  "The string caught on a fence and the poor animal began to cry.",
  "{p} worked the knot loose with cold fingers. The dog ran ahead, stopping at every turn to wait.",
  "The little dog was already asleep at the foot of the bed."),
 ("The short way up was under water. Only the long road through the orchard was still open.",
  "In the orchard the branches hung so low that even a child would have had to bend.",
  "{p} crawled on hands and knees until there was grass underfoot again.",
  "There were leaves in every pocket and even a few down the back of the shirt."),
 ("The last few steps were gone. Somebody had pulled them out to mend the wall.",
  "For a moment the top seemed as far away as the moon.",
  "Then {p} saw the marks where the steps had been and found a place for each foot.",
  "Next morning the first job would be to put back the steps."),
 ("A girl in a {c} coat stood at the gate. She was trying to carry an enormous box.",
  "Inside it were five sleepy kittens and a very cross cat.",
  "Between them they pushed the box through the gate and the girl ran to fetch her mother.",
  "The girl came back later with all five kittens in the hood of her coat."))
PATHS=("There was a dry place at the top of the hill.",
       "From the hill it was possible to reach every house in the valley.",
       "Everyone in the village knew the warning from the hill.",
       "The old people had taught the children what to do at the first warning.")
HOME=("The first family was already climbing the hill","A long line of people appeared on the road",
      "The village began to empty","Children came running up the path","Every door in the square flew open")
EMPTY=("the last house was empty","every child was safely on high ground",
       "there was nobody left below","the last family had reached the hill")
WORDS=("Nobody would have to spend the night alone.","There were enough blankets to go round.",
       "Soon it would be time for soup.","Somebody started a game of guessing the stars.",
       "The river was still rising, but the children had started to play again.")
KEYS=("early","middle","late","end")


def write(r,z,name,thing):
    """Return prose and spans after the first name, first object, use and callback."""
    p=PENS[name]
    k,thing_name,feel,later=SMALL[thing]
    pick=r.choice
    place,sign,sender,people,noise,col=map(pick,(PLACES,SIGNS,TOKENS,LISTEN,NOISE,COLOUR))
    jobs=root.JOBS[z["j"]]
    arm=root.DEVICES[z["d"]]
    obstacle,alarm,solution,ending=[s.format(p=p,c=col)for s in pick(OBSTACLES)]
    lines=[]
    def say(x):lines.append(x)
    say(p+pick((f" was the {z['job']} at {place}.",f", the village {z['job']}, was coming home from {place}.",
                f" was a {z['job']} who lived near {place}.",f" worked as a {z['job']} close to {place}.")))
    say(pick((f"The first sign of trouble was {sign}.",f"That morning {p} saw {sign}.",
              f"One wet afternoon there was a strange sight outside. It was {sign}.",
              f"On the day the river came over its banks, {p} noticed {sign}.")))
    first=" ".join(lines)
    say(pick((f"In one pocket was {thing_name}, {feel}.",f"{p} took out {thing_name}. It was {feel}.",
              f"{p} had {thing_name} in a pocket, {feel}.",f"Inside a coat pocket lay {thing_name}, {feel}.")))
    say(pick((f"It had been a present from {sender}.",f"It was all that {sender} had been able to give.",
              f"{p} had promised {sender} to keep it safe.")))
    second=" ".join(lines)
    say(pick((f"Down below, {people} could see nothing of the rising water.",
              f"Somewhere beyond {place}, {people} could still be waiting for a ride home.",
              f"But who would warn the people below? Even a shout would be lost in {noise}.")))
    say(pick(PATHS))
    if r.randrange(2):say(f"Before setting out, {p} {pick(jobs[2:])}.")
    say(obstacle)
    say(alarm)
    say(solution)
    say(pick((f"At last {p} reached the top. It was hard to hear anything over {noise}.",
              f"At the top, {p} looked back. The water had already reached {place}.",
              f"From up there, even {place} looked small enough to hold in one hand.",
              "Up on the hill there was just time for a warning.")))
    third=" ".join(lines)
    say(pick((p,f"With a deep breath, {p}",f"Without waiting another moment, {p}",
              f"As the water rose, {p}"))+" "+pick(arm[2:4])+".")
    say(pick(arm[4:]))
    say(pick(HOME)+pick(("."," at once."," just in time."," in the distance.")))
    say(pick((f"{p} counted until {pick(EMPTY)}.",f"By the time the water covered {place}, {pick(EMPTY)}.",
              f"The sun had only just gone down when {pick(EMPTY)}.")))
    fourth=" ".join(lines)
    say(pick((f"Only then did {p} remember the little gift.",f"Safe at last, {p} felt inside a pocket.",
              f"By the time {p} reached into a pocket it was almost dark.")))
    say(pick((f"Now {p} could {later}.",f"It was a good time to {later}.",
              f"{p} decided to {later}.",f"What a lucky thing to have kept it. It meant that {p} could {later}.")))
    say(ending)
    say(pick(WORDS))
    return " ".join(lines),(first,second,third,fourth)


def scenario(which,j,d):
    z=f.scene(which,j,d)
    return z,z["setup"]+" "+REQUESTS[FORMS.index(which)]


def run(r,index):
    # Different content in each of the four practice story streams. The
    # crossed arm shifts labels by one stream within these four only.
    directions=list(range(4))
    r.shuffle(directions)
    names=r.sample(range(len(PENS)),4)
    objects=r.sample(range(len(SMALL)),4)
    for d,n,t in zip(directions,names,objects,strict=True):
        z=f.worlds(r)[d]
        story,stages=write(r,z,n,t)
        q=z["setup"]+" "+r.choice(DRAFTS)
        reply=PENS[n]
        changed=r.choice([name for name in PENS if name!=reply])
        calls=[f.post(q,story,2,z),f.post(*f.aside(r,index%2),1)]
        more=[f.post(r.choice(PEOPLE),reply,6),f.post(r.choice(THINGS),TERMS[t],6)]
        r.shuffle(more)
        calls+=more+[f.post(r.choice(AMEND).format(changed),changed,6)]
        yield calls,(n,t,stages)
    yield f.direct(r,1+index%3,index)[0],None
    yield f.delayed(r,index,1)[index%2],None
    yield [f.post(*f.aside(r,(index//2)%2),1)],None
    yield [f.post(*original.practice(r,4+index%4)[0],(6,6,1,0)[index%4])],None


def generate(i):
    assert i in (1,2,3)
    r=random.Random(SALT+i)
    for index in range(STEPS):
        yield list(run(r,index))


def stories(i):
    for batch in generate(i):
        for turns,labels in batch:
            if labels is not None:yield turns[0][1]
