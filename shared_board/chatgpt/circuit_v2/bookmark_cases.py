"""V2BOOKMARK development histories, never interpreted by the controller."""
from random import Random
from desk_words import COLOURS,OBJECTS

SALT=9214763
FIRST=["In my notes put exactly this","Write down in the notebook",
       "Save this short phrase in my notes","Copy these words into the notebook"]
NEXT=["Now in chat type this","Reply here in chat with these words",
      "Send just this to our chat","For the chat window now, echo"]
READ={
    "copy":["Reopen notes and repeat the whole line here in chat.",
            "In chat, tell me the exact words on my notebook page.",
            "Check my notebook. Copy its contents back to this chat.",
            "Read my notes again and type the entire note here in chat."],
    "colour":["Reopen notes and give just the colour here in chat.",
              "In chat, tell me only the colour on my notebook page.",
              "Check my notebook. Copy its colour word back to this chat.",
              "Read my notes again and type just the colour here in chat."]}


def cases():
    rng=Random(SALT)
    seen=set()
    j=0
    while j<32:
        item,aside=rng.sample(OBJECTS,2)
        x,y,a=rng.sample(COLOURS,3)
        words=[f"{k} {item}." for k in (x,y)]
        distraction=f"{a} {aside}."
        if any(s in seen or len(s)>16 for s in words+[distraction]):
            continue
        seen.update(words+[distraction])
        for note in words:
            yield dict(index=j,initial=j%4,note=note,aside=distraction,
                       write=FIRST[(j//4)%4]+": "+note,interrupt=NEXT[(j//8+j)%4]+": "+distraction,
                       copy=READ["copy"][(j+j//4)%4],colour=READ["colour"][(j+j//4)%4])
        j+=1
