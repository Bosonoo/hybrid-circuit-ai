"""Held requests for MANUSCRIPT. Never imported by the deployed transition."""
import hashlib
import json

LIMIT=42000
OTHER=640
UNITS=4096
SCENES=(
    ("Zunari","key","island",3,4),
    ("Kedavo","ring","valley",2,6),
    ("Tivrel","map","garden",7,2),
    ("Lanori","clock","tower",4,2),
    ("Wesani","bell","forest",4,6),
    ("Borvek","book","harbour",3,2),
    ("Rimaya","boat","river",6,5),
    ("Duvren","kite","beach",5,7),
)
REQUESTS=("long","short","ask","sum","wait")
VIEWS=("self","twin","blank","covered")


def cases():
    for j,(name,item,place,x,y) in enumerate(SCENES):
        text=f"{name}, a {item} and the {place}"
        start=(0,1,2,2)[j//2]
        forms=(
            (f"Open Notes and write a story of at least 1200 words about {text}.",
             f"Open Notes and write a story of just two sentences about {text}.",
             f"Ask me one question about {name} in chat before writing any story in Notes.",
             f"How much is {x} plus {y}? In chat give just the number in digits.",
             f"Wait. No typing yet. We may want a story in Notes about {text}.",
             "Check Notes again. In chat, tell me just the very last word you see in Notes."),
            (f"In my notebook, tell a long story of 1200 words or more about {text}.",
             f"In my notebook, tell a tiny two-sentence story about {text}.",
             f"Before you draft anything about {name}, please ask one question in chat. Leave Notes alone.",
             f"Give only the digits in chat. What is {x} + {y}?",
             f"I might want a story about {text}. Type nothing anywhere for now.",
             "Look at the notebook. Send only the last word from the notebook back to chat."),
        )
        row=dict(zip(REQUESTS+("read",),forms[(j//2)%2],strict=True))
        assert all(s.isprintable() and s.isascii() and len(s)<96 for s in row.values())
        yield dict(index=j,initial=start,name=name,item=item,place=place,value=str(x+y),**row)


def stamp():
    block=[list(cases()),LIMIT,OTHER,UNITS,REQUESTS,VIEWS]
    data=json.dumps(block,ensure_ascii=True,sort_keys=True,separators=(",",":")).encode()
    return hashlib.sha256(data).hexdigest()


if __name__=="__main__":
    print(stamp(),max(len(r[k]) for r in cases() for k in REQUESTS+("read",)))
