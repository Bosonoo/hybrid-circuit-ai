"""R3GLYPH. Synthetic names for a one-exposure lesson. No private text."""
from functools import lru_cache
import hashlib
from pathlib import Path
import re
import string
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))

WORDS=16
CHARS=12
ALPHA=string.ascii_lowercase
SIGNS=54
SILENT,TEACH,ASK,POINT,DRAW,PLACE=range(6)

SHOW=(
    "This is a {}.", "That is a {}.", "This one is {}.", "It's a {}.",
    "I call this {}.", "Here is {}.", "I name this one {}.", "Name this one {}.",
    "Call it {}.", "Let this be {}.", "Please call this one {}.",
    "Now this is a {}.", "I am showing you {}.", "The name here is {}.",
    "This is called {}.", "From now on this is {}.", "Actually this is {}.",
    "The new name is {}.", "Name it {} now.", "Call this {} instead.",
)
WHO=(
    "What is this?", "What is this called?", "What is that?", "Which one is this?",
    "What's that one?", "Name this.", "Name that.", "What am I pointing at?",
    "What do I call it?", "Say the name.", "Can you tell me the name?",
    "What is its name?", "What do you see?", "Name the one I am showing.",
    "Remind me what this is.", "What's the name of this one?", "Which one is here?",
)
WHERE=("Point to {}.", "Find {}.", "Where is the {}?", "Point at {}.",
       "Find the {}.", "Where is {}?", "Show me where {} is.", "Touch the {}.",
       "Point to the {}.", "Can you find {}?", "Which one is {}?", "Go to {}.")
PAINT=("Draw {}.", "Draw the {}.", "Please draw a {}.", "Sketch {}.", "Paint {}.",
       "Make a picture of {}.", "Sketch the {}.", "Draw {} from memory.",
       "Can you paint {}?", "A drawing of {} please.", "Draw me a {}.",
       "I would like a picture of {}.", "Make a drawing of the {}.", "Paint the {}.")
PAIR=("Put {a} {r} {b}.", "Place {a} {r} {b}.", "Draw {a} {r} {b}.",
      "Please put the {a} {r} the {b}.", "Sketch the {a} {r} {b}.",
      "Paint {a} {r} the {b}.", "Could you draw {a} {r} {b}?",
      "Show {a} {r} {b}.", "Make a picture with {a} {r} {b}.",
      "I want {a} {r} {b}.", "Put a {a} {r} a {b}.")
REL=(("left of","to the left of","on the left of"),("right of","to the right of","on the right of"),
     ("above","on top of","over"),("below","under","underneath"))
CHAT=("Hello.", "What is my name?", "How are you?", "Thanks.", "Where do I live?",
      "What is my dog's name?", "Good night.", "How many pens do I have?",
      "What is my picture?", "Draw my picture.", "Is the light on?",
      "The ball is under the left cup.", "I have two pens.", "Make it small.",
      "Actually, my cat is called {}.", "My dog is called {}.", "What is my cat called?",
      "My friend is called {}.", "My sister's name is {}.", "My brother is called {}.",
      "I flip the switch.", "Repeat that name.", "What did I name them again?",
      "I swap the left cup and the right cup.", "I get two more pens.", "Thank you.")
HOLD=("Don't draw {}.", "Never point at {}.", "I saw {}.", "Don't paint {}.",
      "Please do not sketch {}.", "I am going to draw {}.", "I was thinking about {}.",
      "I will draw {}.", "No picture of {}.", "Do not draw {}.",
      "I have not asked you to draw {}.", "I like {}.", "I can draw {}.",
      "I want to talk about {}.", "No sketch of {}.", "Don't show me {}.",
      "Never sketch {}.", "What do you think about {}?", "Do not point at {}.")

# No complete held question, order or teaching template appears above.
SHOW_NEW=("This one here is a {}.", "I call this one a {} now.", "The name of that is {}.",
          "This is a {} now.", "Please name this {}.", "This here is called a {}.",
          "Here is one called {}.", "I want to call it {}.")
WHO_NEW=("Tell me what that one is called.", "Say what you see here.",
         "Remind me of the name of this one.", "What is the name here?",
         "What do I call this one?", "Name what I am pointing at.",
         "Which one am I showing?", "What is the name of that?")
WHERE_NEW=("Please find the {}.", "Can you point at the {}?", "Find {} for me.",
           "Where is {} now?", "Could you point to {}?", "Point at the {} please.",
           "Please show me where {} is.", "Point to {} now.")
PAINT_NEW=("Draw {} for me.", "Can you sketch the {}?", "Please paint a {}.",
           "Sketch {} from memory.", "Draw a picture of {} please.",
           "I want a drawing of {}.", "Please sketch a {}.", "Make a picture of the {}.")
PAIR_NEW=("Please place {a} {r} {b}.", "Draw the {a} {r} the {b}.",
          "Could you paint {a} {r} {b}?", "Sketch {a} {r} {b} for me.",
          "Put {a} {r} {b} now.", "Please show {a} {r} {b}.", "Paint a {a} {r} a {b}.",
          "Draw me a {a} {r} a {b}.")
HOLD_NEW=("Please don't paint {}.", "Do not point to the {}.", "I'm thinking about {}.",
          "I will draw the {}.", "Never draw {}.", "I saw a picture of {}.",
          "I can sketch {}.", "No drawing of {} please.")
for old,new in zip((SHOW,WHO,WHERE,PAINT,PAIR,HOLD),
                   (SHOW_NEW,WHO_NEW,WHERE_NEW,PAINT_NEW,PAIR_NEW,HOLD_NEW),strict=True):
    assert not set(old)&set(new)


def words(line):
    return re.findall("[a-z]+",line.lower())


def chars(word):
    return [ord(c)-96 for c in word[:CHARS]]


def key(digits):
    return sum(d*27**i for i,d in enumerate(digits))


def table():
    terms=SHOW+WHO+WHERE+PAINT+PAIR+CHAT+HOLD+sum(REL,())
    tokens={v for fmt in terms for v in words(re.sub(r"[{][a-z]?[}]","",fmt))}
    return sorted(key(chars(v)) for v in tokens)


@lru_cache(maxsize=1)
def excluded():
    return frozenset(v for fmt in SHOW+WHO+WHERE+PAINT+PAIR+CHAT+HOLD+sum(REL,())+
                     SHOW_NEW+WHO_NEW+WHERE_NEW+PAINT_NEW+PAIR_NEW+HOLD_NEW for v in words(fmt))


def name(r,seen,held,length):
    for _ in range(3000):
        value="".join(r.choices(ALPHA,k=length))
        bucket=key(chars(value))%4
        if (bucket==0)==held and value not in seen and value not in excluded() and value not in ("dax","wug"):
            seen.add(value)
            return value
    raise ValueError("Ran out of labels")


def encode(lines):
    result=np.zeros((len(lines),WORDS,CHARS),np.int64)
    for i,q in enumerate(lines):
        for j,v in enumerate(words(q)[:WORDS]):
            sample=chars(v)
            result[i,j,:len(sample)]=sample
    return torch.from_numpy(result)


def name_code(names):
    return encode(names)[:,0]


def letters(word):
    # Same layout as the pressure contacts used by the spelling current.
    import torch.nn.functional as F
    n=word.ne(0).sum(-1,keepdim=True)
    pos=torch.arange(CHARS+2,device=word.device)
    value=F.pad(word,(0,2))-1+26*pos.ne(0)
    sites=torch.where(pos>=n,52+pos.eq(n+1).long(),value)
    gate=sites[...,None].eq(torch.arange(SIGNS,device=word.device))
    return (gate & ((pos<=n+1)&n.gt(0))[...,None]).float().flatten(-2)


def digest(*arrays):
    h=hashlib.blake2b(digest_size=16)
    for x in arrays:
        h.update(str((x.shape,x.dtype)).encode())
        h.update(x.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
