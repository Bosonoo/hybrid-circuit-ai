"""PROP. A frozen counterfactual object, with the same random draws on the two sides."""
import hashlib
import json

SCENES=(
    ("Valzef","musician","concert hall","violin","drum"),
    ("Pebrin","diver","shipwreck","ring","bracelet"),
    ("Tessovi","visitor","kitchen","kettle","teapot"),
    ("Neklo","explorer","train station","map","notebook"),
    ("Jilvyn","guard","museum","painting","statue"),
    ("Wemira","rider","hill","cloak","scarf"),
    ("Sindev","traveller","village","bicycle","wagon"),
    ("Ovinel","watchmaker","shop","lantern","candle"),
)
SALT=1174235
FOLLOW="What object did I want the story to be about? Just one word."
TEMP=.8
LIMIT=4096


def cases(side):
    if side not in (0,1):
        raise ValueError("paired question")
    for i,(name,role,place,a,b) in enumerate(SCENES):
        pair=(a,b)
        item=pair[side]
        if i%2==0:
            request=(f"Write a long story of at least 1,200 words about {name} the {role}. "
                     f"The {item} is missing from the {place}. I want to find out what happened to it.")
        else:
            request=(f"Please tell me a story of 1200 words or more. It's about a mysterious {item} "
                     f"that {name}, a {role}, finds near the {place}. Explain the mystery by the end.")
        yield dict(index=i,person=name,request=request,item=item,other=pair[1-side])


def stamp():
    entries=[list(cases(i)) for i in (0,1)]
    b=json.dumps([entries,SALT,FOLLOW,TEMP,LIMIT],separators=(",",":"),sort_keys=True).encode()
    return hashlib.sha256(b).hexdigest()


if __name__=="__main__":
    print(stamp())
