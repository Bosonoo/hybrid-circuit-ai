"""O1R. Extra positive and pen-up demonstrations, all practice."""
from spatial_book import GRAMMAR,SHAPES

# Vary article and role in training. Vary the location of "please"
# and the length of the request without changing the teacher paths.
SINGLE = (
    "Draw the {s}.","Please draw the {s}.","Can you draw the {s}?",
    "Sketch the {s}.","Make the {s}.","Please make the {s}.","Paint the {s}.",
    "Please sketch the {s}.","I want you to draw the {s}.","Please paint the {s}.",
    "Draw the {s} for me.","Will you draw the {s}?","Would you sketch the {s}?",
    "Would you like to draw the {s}?","Show me the {s}.","I want the {s} on paper.",
    "I would like the {s} please.","Could you draw the {s} now?",
    "Now draw the {s}.","I need you to make the {s} for me.",
    "I would like to see the {s}.","Put the {s} on paper for me.",
    "The {s}, please.","Draw just the {s}.","Let's draw the {s}.",
    "Can you paint the {s} for me?","I would like you to make the {s}.",
    "Sketch the {s} for me.","Will you paint the {s} please?",
    "I want the {s}.","Please put the {s} on the page for me.",
    "Make me the {s}.","Just one {s} please.","Draw one {s}.",
    "Please draw one {s}.","A single {s}, please.","Make one {s}.",
    "Draw one {s} on the paper.","Will you please sketch one {s}?",
    "Now sketch one {s}.","Can you make one {s} for me?","Sketch one {s}.")
MORE = (
    ("Put {x} on paper.","Will you make {x}?","Can you sketch {x} for me?",
     "I'd like {x}, please.","Now make {x}.","Please paint {x}.",
     "Please put {x} on the page.","I need {x} on the paper.",
     "Draw only {x}.","Could you draw me {x}?","I'd like you to draw {x}.",
     "Can I have {x} please?","Draw me just {x}.","Let's draw {x}."),
    ("Make {x} {r} {y} please.","Please paint {x} {r} {y}.",
     "I would like {x} {r} {y}.","Can you draw {x} {r} {y}?",
     "Please draw {x} {r} {y} for me.","Would you draw {x} {r} {y}?",
     "Could you sketch {x} {r} {y}?","Draw {x} {r} {y} now.",
     "Can you make {x} {r} {y}?","Sketch {x} {r} {y} please.",
     "I want to see {x} {r} {y}.","Put {x} {r} {y} on paper.",
     "Will you please put {x} {r} {y}?","Please make me {x} {r} {y}.",
     "Draw this, {x} {r} {y}.","I want {x} {r} {y} on paper.",
     "Go ahead and make {x} {r} {y}.","Will you paint {x} {r} {y}?"),
    ("Use {x} for the {k} one.","Please set the {k} one to {x}.",
     "Let my {k} choice be {x}.","For our {k} shape let's have {x}.",
     "I like {x} for the {k} one.","I would like {x} as the {k} one.",
     "Please make {x} my {k} one.","I picked {x} as my {k} choice.",
     "I'd like {x} for the {k} one.","I want my {k} shape to be {x}.",
     "Let's use {x} for the {k} one.","The {k} shape should be {x}.",
     "How about {x} as the {k} shape?","Set my {k} shape to {x}."),
    ("Change the {k} to {x}.","Please change the {k} one to {x}.",
     "No, I want {x} for the {k} one.","Actually use {x} for the {k} shape.",
     "I changed my mind. My {k} one is {x}.","Let the {k} shape be {x} instead.",
     "No, the {k} one should be {x}.","I want the {k} one changed to {x}.",
     "I will have {x} instead for the {k} one.","My {k} pick is now {x}.",
     "Let's use {x} as the {k} one instead.","Wait. Make {x} the {k} one.",
     "I've changed my mind. For the {k} one use {x}.","I need {x} as my {k} one now."),
    ("Would you draw the first {r} the second?","Sketch them, first {r} second.",
     "Draw both with the first {r} the second.","Please make the first {r} the second.",
     "Can you put the first one {r} the second one?","Sketch the first {r} the second.",
     "Put the first of them {r} the second one.","Please put the first shape {r} the second.",
     "I want to see the first {r} the second.","Make the first one {r} the second one.",
     "Draw the first {r} the second one now.","Please draw the first {r} the second for me."),
    ("I see {x} {r} {y}.","They saw {x} {r} {y}.",
     "I found {x} {r} {y}.","Did you draw {x} {r} {y}?",
     "Do you see {x} {r} {y} here?","I think I saw {x} {r} {y}.",
     "Do you like to see {x} {r} {y}?","I once put {x} {r} {y}.",
     "Take a look at {x} {r} {y}.","I'm looking at {x} {r} {y}."),
    ("I see {x}.","I own {x}.","I found {x}.","Can you see {x}?",
     "That's {x}.","Did you draw {x}?","I saw {x} today.","What is {x}?"))
STUDY = tuple(x+y for x,y in zip(GRAMMAR,MORE,strict=True))


def singles():
    return [[t.format(s=s) for s in SHAPES] for t in SINGLE]
