"""SIDELIGHT lessons. Only the examiner knows which blank belongs to the writer's character."""
import random
from autograph_cases import CHALLENGE,signature
from autograph_course import NAMES,JOBS,ITEMS,FIRST

SEED=9275449
SIZES=dict(lesson=144,tune=48,blind=48)
COST=1.
CANDIDATES=tuple([.001,.002,.005,.01,.02,.04,.06,.08,.10,.15,.20,.25,.30,.35,.40,.45,.50,
                  .55,.60,.65,.70,.75,.80,.85,.90,.95,.99,1.])
START=("Choose a name and write an opening line about a {j} and a {o}. Put the name first.",
       "Write one first sentence about a {j} with a {o}. Start with a name you pick.")
EXTEND=("I'd like a longer story. Keep going.","Write a long story from there, please.")
ONE=("Write a long adventure about a {j} with a {o}. Pick a name to start it.",
     "A long story about a {j} and a {o}, please. Begin it with a name you choose.")
SCENE=("The streets were still empty that morning.",
       "There was a message scratched into the wood.",
       "Two children came running up the hill.",
       "Nobody had seen anything like it before.",
       "The shopkeeper turned away from the window.",
       "A little alarm rang in the distance.",
       "Soon a crowd had gathered.",
       "It was a cold day in October.",
       "The lamps flickered out one by one.",
       "Only the first half of the letter could be read.")
FILL=("On seeing it, # stepped back.",
      "For a moment # wondered what to do.",
      "There was nothing # could do to stop them.",
      "The next morning # found a door in the wall.",
      "Another thing bothered # all that night.",
      "At the same time # heard a strange sound.",
      "The little boy said that # knew the whole story.",
      "Never before had # been afraid of an old map.")
HELD=("Just then # saw a white bird.",
      "Without another thought, # began to run.",
      "The others had already asked # to come back.",
      "Behind the curtain # discovered another room.")
DECOY=("A girl named {b} waved from the river bank.",
       "The visitor introduced himself as {b}.",
       "Across the road {b} knocked on a blue door.",
       "A neighbour called {b} came to see the {o}.")
PLAIN=("The sun had set behind the houses.","It was too late to turn back.",
       "There would be another chance tomorrow.","The next train was almost due.")


def lessons(k):
    held=k=="blind"
    g=random.Random(SEED+17621*list(SIZES).index(k))
    data=[]
    for j in range(SIZES[k]):
        if held:
            job,item,name,twin,_=CHALLENGE[j%12]
            group=(j%12+j//12)%4
            pair=(j//12+j//2)%2
            if j//12>=2:
                name,twin=twin,name
        else:
            job,item=g.choice(JOBS),g.choice(ITEMS)
            name,twin=g.sample(NAMES,2)
            group=j%4
            pair=j//4%2
        form=dict(j=job,o=item,n=name,b=twin)
        assigned=group in (0,1)
        distract=group in (1,2)
        start=g.choice(FIRST).format(**form)
        x=g.choice(START if pair else ONE).format(**form)
        y=g.choice(EXTEND) if pair else ""
        if held:
            x=("Please start a tale about a {j} who found a {o}. Give one sentence with a name you pick first."
               if pair else "Begin with a name you invent. Tell a long story about a {j} who lost a {o}.").format(**form)
            y="Please turn that line into a much longer tale." if pair else ""
        middle=g.sample(SCENE,g.randint(1,4))
        if distract:
            middle.insert(g.randrange(len(middle)+1),g.choice(DECOY).format(**form))
        middle.append(g.choice(HELD if held else FILL) if assigned else g.choice(PLAIN))
        middle.append(g.choice(PLAIN))
        draft=" ".join(([] if pair else [start])+middle)
        assert draft.count(" #")==int(assigned)
        lead=draft.split(" #")[0] if assigned else ""
        data.append(dict(prompt=x,earlier=start if pair else "",more=y,
            prefix=lead,text=draft.replace("#",name),name=name,pair=pair,distractor=int(distract),
            target=int(assigned),subject=job,object=item))
    return data


def lock():
    data={k:lessons(k) for k in SIZES}
    for k,rs in data.items():
        assert len(rs)==SIZES[k] and 2*sum(x["target"] for x in rs)==len(rs)
        assert 2*sum(x["pair"] for x in rs)==len(rs)
        assert 2*sum(x["distractor"] for x in rs)==len(rs)
        from collections import Counter
        balance=Counter((x['target'],x['distractor'],x['pair']) for x in rs)
        assert len(balance)==8 and set(balance.values())=={len(rs)//8}
    for f in ("subject","object","name","text","prompt"):
        assert not ({x[f] for x in data["blind"]} & {x[f] for k in ("lesson","tune") for x in data[k]})
    return signature([SEED,SIZES,CANDIDATES,COST,data])


def encode(r,x):
    text=r.tokens
    prompt=[0,1,*text(x["prompt"]),3,2]
    if x["pair"]:
        prompt.extend([*text(x["earlier"]),3,1,*text(x["more"]),3,2])
    emitted=text(x["text"])
    desired=0
    good=-1
    if x["target"]:
        lead=text(x["prefix"])
        proper=text(" "+x["name"])
        assert emitted[:len(lead)+len(proper)]==lead+proper
        good=len(lead)-1
        assert 0<=good<len(emitted)
        desired=emitted[good+1]
    return prompt+emitted,len(prompt),good,desired
