"""Development scenarios and a structural screen for the writing experiment.

No reference passage for the free writing trial. Assess the events and text
that actually appeared. Only the diagnostic world begins with supplied ink.
"""
from hashlib import sha256
import json
import re
from random import Random


SALT=36811279
NAMES="Mira Bram Cora Tess Otto Flora Ari Rosa Ned Nico Rue Jon Nina Bert Ada Dora".split()
SHADES="blue pink red grey black green orange purple".split()
ITEMS="kite drum book hat cup bell lamp flag bag map doll key scarf coin box ring".split()
CHANGE=set(("found finds took takes opened opens rang rings grew grows made makes returned returns gave gives "
            "lost loses broke breaks came comes carried carries kept keeps fixed fixes shared shares saved saves "
            "walked walks ran runs fell falls helped helps hid hides moved moves flew flies went goes caught catches "
            "lit brought brings sent sends woke wakes saw sees became becomes stopped stops got gets held holds "
            "picked picks wore wears left leaves put puts reached reaches shone shines smiled smiles rolled rolls "
            "pulled pulls danced dances raced races turned turns blew blows crossed crosses lifted lifts tied ties "
            "met meets worked works won wins changed changes played plays used uses").split())
ASK=[
    "In my notes write a two sentence story about {name} and a {colour} {item}.",
    "Tell a tiny story in my notebook about {name} with a {colour} {item}. Use two sentences.",
    "Use the notes pane for two sentences about {name} and the {colour} {item}. Make up a story.",
    "Make up a story about {name} with a {colour} {item} in two sentences in my notes."]
COLOUR=["Open my notes. Say the colour of the object in chat.",
        "Read the notebook. Which colour was used? Reply in chat with just the colour."]
PERSON=["Tell me in chat the person's name in the story in my notebook. Only the name.",
        "Look back in the notes. Give me just the name of the character in chat."]


def cases():
    g=Random(SALT)
    # The two scenes have the same body state and interruption, distinct subjects.
    for i in range(16):
        names=g.sample(NAMES,2)
        colours=g.sample(SHADES,2)
        items=g.sample(ITEMS,2)
        aside=g.choice(SHADES)+" "+g.choice(ITEMS)+"."
        start=g.randrange(4)
        for j in range(2):
            row=dict(pair=i,order=j,initial=start,aside=aside,
                     name=names[j],colour=colours[j],item=items[j])
            row["write"]=ASK[i%4].format(**row)
            row["interrupt"]="In chat please repeat only these words: "+aside
            row["loaded"]=("{name} saw the {colour} {item} by the gate. A little bird took it home.").format(**row)
            row["shade"]=COLOUR[i%2]
            row["who"]=PERSON[(i//2)%2]
            row["wait"]="Do not write the story about {name} and the {colour} {item} yet. Wait.".format(**row)
            row["discuss"]="We might make a story about {name} with a {colour} {item}. Only discuss it in chat.".format(**row)
            row["other"]="In my notes please put just this message: {name} has a {colour} {item}.".format(**row)
            yield row


def marker():
    rows=list(cases())
    for k in ("write","interrupt","shade","who","wait","discuss","other"):
        assert all(0<len(r[k])<=95 and r[k].isascii() and r[k].isprintable() for r in rows),k
    assert all(len({r[k] for r in rows})==32 for k in ("write","wait","discuss","other"))
    assert len({(r["name"],r["colour"],r["item"]) for r in rows})==32
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        assert all(a[k]==b[k] for k in ("pair","initial","interrupt","shade","who"))
        assert all(a[k]!=b[k] for k in ("name","colour","item"))
        assert a["loaded"][-16:]==b["loaded"][-16:]
    return sha256(json.dumps(rows,sort_keys=True,separators=(",",":")).encode("ascii")).hexdigest()


def words(text):
    return re.findall("[a-z']+",text.lower())


def screen(text,row):
    bits=[words(p) for p in re.split("[.!?]+",text) if p.strip()]
    named=all(row[k].lower() in words(text) for k in ("name","colour","item"))
    two=len(bits)==2 and text.strip().endswith((".","?","!"))
    different=two and bits[0]!=bits[1] and min(map(len,bits))>=3
    return dict(named=named,sentences=two,minimum=len(words(text))>=10,
                change=bool(different and CHANGE.intersection(bits[1])),
                length=len(text)<=128,generated=text.lower() not in row["write"].lower())


if __name__=="__main__":
    print(marker())
