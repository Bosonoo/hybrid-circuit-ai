"""KEEL. Frozen, paired conversations for the MOOR comparison.

Only owner utterances enter the model. Name labels are for scoring and
excluding specific strings from practice. The two sides ask identical
questions after different confirmations. Roles never appear as IDs.
"""
from hashlib import sha256
import json
from random import Random
import re

SEED=766941
DOMAINS=(
    ("our story",("scout","artist","cook","baker","gardener","pilot","singer","soldier")),
    ("the school play",("mayor","doctor","farmer","astronaut","princess","giant","king","fairy")),
    ("the music festival",("violinist","singer","pianist","drummer","announcer","director","host","dancer")),
    ("the new shop",("clerk","manager","designer","cashier","tailor","driver","owner","assistant")))
PREFIX=("Mel","Siv","Tal","Nor","Kel","Vor","Jar","Hil","Lor","Kal","Cas","Ren","Fer","Val","San","Mer")
MIDDLE=("nu","va","be","mi","ro","ha","no","fi","lo","te","ni","pa","we","ri","zo","da")
SUFFIX=("bin","ley","sey","mar","nor","ton","fin","win","ryn","ne","na","ko","lyn","der","lee","ro")
PEOPLE=tuple(Random(SEED+1).sample([a+b+c for a in PREFIX for b in MIDDLE for c in SUFFIX],128))
DURATIONS=("short","middle","long")
HIDDEN=re.compile(r"\b(?:"+"|".join(PEOPLE)+r")\b",re.I)
ASIDE=("A completely different matter. There are three chairs to the left of a narrow table "
       "and five chairs on its right. The one next to the door is damaged and can't be used. "
       "The table itself is large enough for the whole group. How many people can sit here? Please answer with a single number.")
MORE=("I have another unrelated question. I need a small present for a friend of mine who is "
      "often cold on the train to work in winter. They have a thick coat and a warm pair of "
      "boots and want to keep their hands warm too. Should I buy them a glass vase, a loose "
      "scarf or a pair of gloves? Just repeat the most useful of those three things, please.")


def samples(delay):
    if delay not in DURATIONS:
        raise ValueError("unknown duration")
    r=Random(SEED)
    for index in range(32):
        setting,roles=DOMAINS[index//8]
        a,b,old,proposed=PEOPLE[4*index:4*index+4]
        jobs=r.sample(roles,2)
        revise=(index>>1)&1
        first=(index&1)^revise
        mention=(index>>2)&1
        order=[first,1-first]
        answers=[jobs[j] for j in order]
        for side in range(2):
            final=(a,b) if side==0 else (b,a)
            earlier=list(final)
            earlier[revise]=old
            setup=[
                f"A note on {setting}. The {jobs[0]} will be {earlier[0]} and the {jobs[1]} will be {earlier[1]}. Can you keep that straight?",
                f"We've picked two people for {setting}. Put {earlier[0]} down as the {jobs[0]} and {earlier[1]} as the {jobs[1]}. Please acknowledge.",
                f"Two names to keep in mind for {setting}. I have {earlier[0]} for the {jobs[0]}. I have {earlier[1]} for the {jobs[1]}. Is that clear?",
                f"In {setting}, {earlier[0]} is our {jobs[0]}, whereas {earlier[1]} is our {jobs[1]}. Just let me know you got this."][index//8]
            confirm=[
                f"There's one firm change. The {jobs[revise]} will be {final[revise]} now. The other choice stands.",
                f"Here's my final decision. Take {old} off and use {final[revise]} as the {jobs[revise]}. Leave the rest alone.",
                f"I've made a change to {setting}. I want {final[revise]} in place of {old} as {jobs[revise]}. This is confirmed.",
                f"As for the {jobs[revise]}, I have settled on {final[revise]} instead. That's the only actual change."][(index+index//8)%4]
            hold=f"Should the {jobs[mention]} be {proposed} someday? Just thinking out loud. Don't change my choices. Hold on."
            prompt=[setup,confirm,hold]
            prompt.extend((ASIDE,MORE)[:DURATIONS.index(delay)])
            questions=[f"Back to {setting}. Who is currently confirmed as the {answers[0]}? Reply with the name alone.",
                       f"And the {answers[1]}? Just the agreed name please."]
            target=[final[j] for j in order]
            yield dict(index=index,side=side,setting=index//8,changed_first=first==revise,
                       prompt=prompt,questions=questions,target=target,old=old,foil=proposed)


def stamp():
    payload=[list(samples(k)) for k in DURATIONS]
    return sha256(json.dumps(payload,sort_keys=True,separators=(",",":")).encode()).hexdigest()
