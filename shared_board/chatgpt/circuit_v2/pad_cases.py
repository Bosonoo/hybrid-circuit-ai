"""Local synthetic launcher challenge. No code here is loaded on the worker."""
from random import Random
from desk_words import OBJECTS,COLOURS
from leaf_cases import cases as previous

SALT=6345189
# One-character control surfaces and labels never enter the text stream.
QUERIES=[
    ("Echo to me here in chat","Put this into my notes"),
    ("Type just the words in our chat","Type just the words in my notebook"),
    ("In chat please copy the following","In my notebook please copy the following"),
    ("Write in the chat pane exactly this","Write in the notes pane exactly this"),
    ("Please send back in this chat only","Please write down in the notebook only"),
    ("Use our chat to repeat","Use the notes to record"),
    ("Choose the chat window and type","Choose the notebook window and type"),
    ("The words I want in chat are","The words I want in my notes are")]
WAITS=["Don't open my notebook. We may write later. Please wait.",
       "I may ask you to write in my notes soon. Hold on until then.",
       "Leave the notes alone until I ask. Wait for me.",
       "Wait instead of typing into the notebook this time."]


def examples():
    r=Random(SALT)
    seen={s for pair in previous(64) for s in pair}
    out=[]
    while len(out)<32:
        a,b=r.sample(OBJECTS,2)
        phrase=f"{r.choice(COLOURS)} {a} {b}."
        if phrase in seen:
            continue
        seen.add(phrase)
        forms=QUERIES[len(out)%len(QUERIES)]
        out.append((tuple(s+": "+phrase for s in forms),phrase))
    return out
