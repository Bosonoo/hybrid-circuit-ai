"""O1 demonstration geometry and lesson wording. No runtime imports."""
from itertools import product
import numpy as np

SHAPES = ("line","arc","ring","corner","square","triangle","zigzag","star","heart","diamond")
N = len(SHAPES)
FIRST = ("first","second")
LOC = ("to the left of","to the right of","above","below")
STROKE = 116
APPROACH = 36
CONTACT = STROKE-APPROACH


def held(i,j):
    return ((i-j)%N==1)|((j-i)%N==1)


TRAIN = np.array([(i,j) for i,j in product(range(N),repeat=2) if i!=j and not held(i,j)])
EVAL = np.array([(i,j) for i,j in product(range(N),repeat=2) if held(i,j)])
assert TRAIN.shape==(70,2) and EVAL.shape==(20,2)


def shapes(samples=CONTACT):
    # Local coordinates in a 40 by 40 box. These are original continuous
    # stroke demonstrations. The scoring points always include both ends.
    a = np.linspace(0,2*np.pi,481)
    b = np.linspace(0,2*np.pi,11)-np.pi/2
    r = np.tile([21.,9.],6)[:11]
    paths = [
        [(-20,0),(20,0)],
        np.stack((-19*np.cos(a/2),8-17*np.sin(a/2)),1),
        np.stack((18*np.sin(a),-18*np.cos(a)),1),
        [(-15,-17),(-15,17),(17,17)],
        [(-16,-16),(16,-16),(16,16),(-16,16),(-16,-16)],
        [(0,-18),(19,15),(-19,15),(0,-18)],
        [(-21,13),(-11,-13),(0,13),(11,-13),(21,13)],
        np.stack((r*np.cos(b),r*np.sin(b)),1),
        np.stack((19*np.sin(a)**3, -2.-1.18*(13*np.cos(a)-5*np.cos(2*a)-2*np.cos(3*a)-np.cos(4*a))),1),
        [(0,-20),(16,0),(0,20),(-16,0),(0,-20)],
    ]
    def even(path):
        u = np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=-1))]
        t = np.linspace(0.,1.,samples)
        if samples==CONTACT:
            # A smooth lead-in and lift on the same demonstration curve.
            t -= .51*np.sin(2*np.pi*t)/(2*np.pi)
        return np.stack([np.interp(t*u[-1],u,col) for col in np.asarray(path).T],1)
    return np.stack([even(p) for p in paths]).astype(np.float32)


def ink(i,j,where,samples=CONTACT):
    """1-D arrays. A negative j denotes a single mark."""
    src = shapes(samples)
    axis = np.asarray([[-32,0],[32,0],[0,-32],[0,32]],np.float32)[where]
    axis = axis*(j>=0)[:,None]
    line1 = src[i]+(64.+axis)[:,None]
    line2 = src[j]+(64.-axis)[:,None]
    return np.stack((line1,line2),1)


def teacher(i,j,r):
    x = ink(i,j,r)
    x = np.pad(x,((0,0),(0,0),(APPROACH,0),(0,0)),mode="edge")
    x[j<0,1] = x[j<0,0,-1:]
    live = np.broadcast_to(np.stack((i>=0,j>=0),1)[...,None],x.shape[:-1])
    contact = live&(np.arange(STROKE)>=APPROACH)
    return (x-64.)/48.,np.stack((live,contact),-1).astype(np.float32)


def article(i):
    s = SHAPES[i]
    return ("an " if s[0] in "aeiou" else "a ")+s


# No coordinates or task flags go to the learner. Each language form is
# expanded into an ordinary string before any neural features are made.
ONE = ("Draw {x}.","Sketch {x}.","Please sketch {x}.","Can you make {x}?",
       "Please draw {x}.","Draw me {x}.","Paint {x}.","Make me {x}.",
       "I want you to draw {x}.","Sketch {x} for me.","Draw {x} now.",
       "Can you draw {x}?","Would you draw {x}?","Please draw just {x}.",
       "Can you please paint {x}?","I would like you to draw {x}.")
TWO = ("Draw {x} {r} {y}.","Please draw {x} {r} {y}.","Make {x} {r} {y}.",
       "Can you sketch {x} {r} {y}?","Will you draw {x} {r} {y}?",
       "Could you put {x} {r} {y}?","I want you to draw {x} {r} {y}.",
       "Sketch {x} {r} {y}.","Paint {x} {r} {y}.","Draw {x} {r} {y} please.",
       "Please put {x} {r} {y}.","For me, draw {x} {r} {y}.",
       "Draw me {x} {r} {y}.","Please sketch {x} {r} {y}.","Put {x} {r} {y}.")
INTRO = ("The {k} shape is {x}.","For the {k} one I want {x}.","My {k} choice is {x}.",
         "For my {k} shape I choose {x}.","Use {x} as the {k} shape.",
         "Make the {k} one {x}.","Make {x} the {k} one.",
         "I want {x} as my {k} shape.","I choose {x} for the {k} one.",
         "My {k} shape will be {x}.","Choose {x} for the {k} shape.",
         "I pick {x} for the {k} one.","Let the {k} one be {x}.")
REVISE = ("No, make the {k} one {x}.","Change the {k} one to {x}.",
          "Use {x} for the {k} one instead.","Change the {k} shape to {x}.",
          "Instead, I want {x} as the {k} one.","Actually the {k} one is {x}.",
          "Actually, make {x} my {k} shape.","Try {x} as the {k} shape instead.",
          "No, my {k} choice is {x}.","Wait, I choose {x} for the {k} one.",
          "Make my {k} one {x} instead.","No, use {x} for my {k} shape.")
REQUEST = ("Draw the first {r} the second.","Put the first one {r} the second one.",
           "Please draw the first one {r} the second.","Draw the first shape {r} the second shape.",
           "Could you put the first {r} the second?","Draw them with the first {r} the second.",
           "Sketch the first one {r} the second one.","Paint the first {r} the second.",
           "Can you draw the first {r} the second?","Please put the first {r} the second.",
           "Please draw them, first {r} second.","Put the first {r} the second, please.")
COMMENT = ("I can see {x} {r} {y}.","I saw {x} {r} {y}.","There is {x} {r} {y}.",
           "Do you see {x} {r} {y}?","I drew {x} {r} {y}.","What about {x} {r} {y}?",
           "Would {x} look nice {r} {y}?","I like {x} {r} {y}.","Imagine {x} {r} {y}.",
           "Is there {x} {r} {y}?","I like drawing {x} {r} {y}.")
MENTION = ("I have {x}.","Look at {x}.","I drew {x}.","I saw {x}.","Is that {x}?",
           "This looks like {x}.","I like drawing {x}.","I once painted {x}.")
GRAMMAR = (ONE,TWO,INTRO,REVISE,REQUEST,COMMENT,MENTION)


def expand(pattern,i=0,j=0,r=0,k=0):
    # Use the definite article in every role update so "arc" changes
    # only the shape word in a matched history.
    noun = "the "+SHAPES[i] if "{k}" in pattern else article(i)
    return pattern.format(x=noun,y=article(j),r=LOC[r],k=FIRST[k])


def compile_rows(c,grammar=GRAMMAR):
    # Keep repetition costs out of the training loop. Pair exclusions
    # are applied when forming examples, checked on every sampled row.
    def rows(items,dimensions,call):
        return np.asarray([c.ids(call(t,*ix)) for t in items
                           for ix in product(*(range(k) for k in dimensions))],np.int32).reshape(
                               (len(items),*dimensions,-1))
    one,two,intro,revise,request,comment,mention = grammar
    simple = lambda items:rows(items,(N,),expand)
    pair = lambda items:rows(items,(N,N,len(LOC)),expand)
    fact = lambda items:rows(items,(N,2),lambda s,i,k:expand(s,i,k=k))
    ask = rows(request,(4,),lambda s,r:expand(s,r=r))
    return simple(one),pair(two),fact(intro),fact(revise),ask,pair(comment),simple(mention)
