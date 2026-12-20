"""Additional held correction cases, not used by the sensory path or a loss."""
from itertools import product
from pathlib import Path
import random
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import quarters_cases as q
from book_train import signature
from tidemark_cases import CAST

OCCUPATIONS="""mathematician hairdresser cardiologist barber lumberman swimmer collector geologist
stuntman seamstress brickmaker drummer navigator geographer grocer surgeon dressmaker
boatman birdwatcher diplomat cameraman mariner vocalist playwright knitter historian
barrister nightwatchman woodworker ranger brewmaster pathologist receptionist nutritionist
mason fireman clergyman footballer weatherman janitor mapmaker composer trimmer
chef mailman photographer hawker doorman trader watchman joiner pianist racer
glassmaker jeweler coppersmith newsreader cartoonist columnist stylist choreographer
babysitter stonemason presenter candlemaker seafarer lecturer student digger
bandleader bookkeeper firefighter guard programmer shopkeeper pilot
vet camerawoman fisherman barman farmer clockmaker weaver falconer""".split()
THINGS="""scarf parcel crutch coat package coconut skateboard briefcase bookmark smock rattle
mitt wig collar mug photograph sweater dart handkerchief pinwheel cork bench mattress
puppet bouquet padlock saucer chair model grapefruit toaster globe tent stool statue
canoe kettle shilling hoop cart notepad necklace cube tablet medallion ruler teaspoon
handbag monument sketch bonnet boot cheque dress cupcake blackboard basketball
cupboard guitar pocket calculator newspaper biscuit tripod couch toolbox fan
sponge tumbler costume fossil pillowcase microphone mop garment vest ladder jar sailboat
compass mirror truck straw shovel bell feather candle suitcase""".split()
START=(
    "While working as a {job}, {name} came across a {object}.",
    "In our opening, the {object} belongs to {name}. Our lead works as a {job}.",
    "Meet {name}. A {job} by trade, they have a {object} in their room.",
    "Carrying a {object}, a {job} known as {name} arrives at the quay.",
    "The hero in this scene goes by {name}. This {job} is looking for a {object}.",
    "One of my characters is a {job}. You'll recognise {name} by the {object} they bring.")
FILL=(
    "A strip of sun shows under the door. A shape passes by outside the window and the sound of a train fades in the distance.",
    "The shutters have been closed since the early morning and the street is waiting for the heat of the day to pass.",
    "Snow melts slowly on the steps. A small stream runs along the side of the path before disappearing into the drain.",
    "In the city below us the first lights are coming on and the roofs are still bright from the last rays of sun.",
    "Between the small white houses is a little garden where a row of rose bushes has grown tall this spring.",
    "Against the far wall the shadows have become almost too dark to see. A few more minutes and the daylight will be gone.")
UP={
    "change":("Change of plan. I'm setting the {key} to {value}.",
              "Make {value} my final choice for the {key}.",
              "The new {key} is {value}. That's settled.",
              "My decision is final. Swap the {key} for {value}."),
    "imagined":("In a dream, what if the {key} turned out to be {value}?",
                "Picture {value} as the {key} for a second, just for fun.",
                "Imagine another version where I picked {value} for the {key}.",
                "If the {key} had been {value}, what would have happened?"),
    "discussion":("We mentioned {value} for the {key}. Stick with the first choice.",
                  "No revision please. I only wondered if {value} would be a good {key}.",
                  "Should we talk about {value} for the {key}? Leave everything as it stands.",
                  "I changed my mind about changing the {key} to {value}. Keep the original.")}
QUESTION={
    "name":("How do we spell the main character's name? Just that.",
            "What do we call the person? One name.",
            "Remind me of their name in a single word.",
            "Which name is in the story at this point?"),
    "job":("What do they do for a living? Just the job.",
           "Name their profession. A single word please.",
           "Which job did I end up picking?",
           "Give me the occupation, nothing else."),
    "object":("Which item did I go with? Answer in one word.",
              "Now tell me the object's name only.",
              "What thing belongs in this version? Only that word.",
              "The prop for the scene, in one word please?")}


def held_values():
    used=set(q.OLD)|set(q.JOBS)|set(q.THINGS)|{w for tup in CAST for w in tup}
    for pool in q.lists():
        for values in pool.values():
            used.update(values)
    for name in q.KEYS:
        used.update(x["expected"] for x in q.archive(name))
    names=["".join(s) for s in product("FLQPRC","aeiou","sdmv","aeiou","nltr")]
    noisy={"Lemon","Liven","Ruder","Fiver","Flour","River","Cover","Piper","Rover","Fever","Rider","Cider","Riser","Later"}
    r=random.Random(807289)
    out={}
    for tag,source in zip(q.KEYS,(names,OCCUPATIONS,THINGS),strict=True):
        suitable=list(dict.fromkeys(w for w in source if w not in used|noisy and w[:1] not in "aeiou"))
        assert len(suitable)>=48,(tag,len(suitable))
        r.shuffle(suitable)
        out[tag]=suitable[:48]
        used.update(out[tag])
    return out


def held():
    vals=held_values()
    for i in range(48):
        who=q.KEYS[i%3]
        other=q.KEYS[(i+1+i//3%2)%3]
        values={k:v[i] for k,v in vals.items()}
        alt=vals[who][(i+17)%48]
        lead=START[(i%3*2+i//3)%6].format(**values)
        filler=FILL[(i%3+i//3*5)%6]
        for j in q.BRANCHES:
            change=j in ("change","unrelated")
            k=who if j!="unrelated" else other
            edit=UP["change" if change else j][i//3%4].format(key=who,value=alt)
            ask=QUESTION[k][i//12]
            truth=alt if j=="change" else values[k]
            before=(lead,filler,edit) if i//6%2==0 else (lead,edit,filler)
            yield dict(before=before,truth=truth,ask=ask,main=who,read=k,branch=j,
                       alternative=alt,old=values[k],delay=(i//6%2)*2)


def audit():
    deck=list(held())
    assert len(deck)==len({(*p["before"],p["ask"]) for p in deck})==192
    assert all(deck[i]["before"]==deck[i+3]["before"] for i in range(0,192,4))
    assert not {r["truth"] for r in deck}&{r["truth"] for r in q.held()}
    assert len({r["before"][0] for r in deck})==48
    return signature(deck)


if __name__=="__main__":
    print(audit(),len(set(r["truth"] for r in held())))
