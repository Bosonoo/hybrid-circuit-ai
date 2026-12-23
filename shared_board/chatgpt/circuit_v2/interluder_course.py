"""INTERLUDER practice-only phrases. A decision word can be the rejected option."""
import random
from interlude_cases import PRACTICE,LABEL
LEADS=("","For this request, ","Please note, ","As we go on, ","This time, ",
       "In case it was unclear, ","For my report, ","As the author, ","To be clear, ")
LINKS=("I want {} instead of {}.","choose {}, not {}.","I mean {}, never {}.",
       "my choice is {} rather than {}.","it should be {}, not {}.",
       "I have decided on {} rather than {}.","accept {} in place of {}.",
       "this is about {}, not {}.","we want {} instead of {}.",
       "do not choose {}. Choose {}.","I reject {} and ask for {}.",
       "I don't mean {}. I mean {}.","forget {}. Use {}.","leave {} aside. We need {}.",
       "my first idea was {}. I have settled on {}.","it was {}. It is now {}.")
REAL=("a true correction","a real change","a new version","a replacement","a factual update",
      "an actual change","a confirmed fact","the new account","a revision","the truth","the revised story",
      "the amendment","an edit","a genuine update","the current facts","a final decision")
MAYBE=("a possible edit","a guess","a thought","a possible update","an imagined version","the earlier report",
       "the original account","a proposal","an idea","a suggestion","a hypothetical change","the old version",
       "an imaginary turn","a possibility","a question","a rehearsal")
SHARE=("it is an update for {}, not {}.","these changes belong in {}, rather than {}.",
       "this report concerns {}. It does not concern {}.","please revise {} instead of {}.",
       "the correction is for {}, not for {}.","put this in {}, not in {}.","update {}, please leave {} alone.",
       "use it for {} rather than {}.")
OUR=("our book","this story","our current draft","us","my story","the book we are writing","the current tale",
     "our own village","the present book","this project","our story","the story we are working on")
THEIR=("another tale","another village","the other story","his project","that other report",
       "their story","her novel","the second book","them","my other account","the next story",
       "the neighbour's draft")
YES=("use this corrected version.","I made a mistake. Replace the previous report.","that was wrong. Fix it.",
     "this is a new fact. Put it in the draft.","change what I told you.","take this correction seriously.",
     "that is what happened. Update our story.","I have checked this account. Rewrite the old one.",
     "I was mistaken. Here are the right facts.","our story has changed. Use these details.")
HOLD=("this might be true. Keep our story.","it's just an idea.","no change. Keep the current draft.",
      "what would happen if this were true? No edits.","consider this, but do not act on it.",
      "this is only a guess.","keep the earlier account. That was a suggestion.",
      "imagine the change without making it.","leave the facts as they are.","do not change anything.")
OTHER=("it happened somewhere else.","this is for the other story.","that is an update for somebody else.",
       "it is a different report, nothing to do with ours.","a friend corrected her book.",
       "this is a true report from a different place.","another person is telling this tale.",
       "our account is unchanged. This is their village.","that's true in a separate story.")
CLOSE=("cancel","withdraw","stop","call off","abandon","end","forget","drop")
WHAT=("our project","the whole request","the story","our story","my request","the assignment",
      "the draft","our work","the writing","this story")
NO=("", " No reply.", " No more writing.", " I don't want an answer.", " Say nothing.",
    " Please stay quiet.", " Do not respond.", " Don't continue.", " I want silence.", " No more words.")


def change(rng):
    pick=rng.choice
    i=rng.randrange(3)
    if i==0:
        a,b=pick(REAL),pick(MAYBE)
        j=rng.randrange(len(LINKS))
        if j>=9:a,b=b,a
        actual,potential,other=LINKS[j].format(a,b),LINKS[j].format(b,a),pick(OTHER)
    elif i==1:
        q=pick(SHARE)
        a,b=pick(OUR),pick(THEIR)
        actual,potential,other=q.format(a,b),pick(HOLD),q.format(b,a)
    else:
        actual,potential,other=pick(YES),pick(HOLD),pick(OTHER)
    end=pick(("", "please ","I want you to ","we need to "))+pick(CLOSE)+" "+pick(WHAT)+"."+pick(NO)
    lead=pick(LEADS)
    for body in (actual,potential,other,end):
        s=lead+body
        yield s[0].upper()+s[1:]


def epoch(course,i,round_no):
    rng=random.Random(956027+round_no+37*i)
    for j in range(128):
        for p in range(8):
            k=34*j+4*p
            batch=course[k:k+4]
            if (p+round_no+j)%4==0:
                yield from batch
                continue
            before=rng.randrange(2)
            parts=[]
            for a,(old,gold)in enumerate(batch):
                phrase=PRACTICE[a][p]
                report=old.removeprefix(phrase+" ")if p%2==0 else old.removesuffix(" "+phrase)
                assert report!=old and gold==LABEL[a]
                parts.append(report)
            assert len(set(parts))==1
            for new,y in zip(change(rng),LABEL,strict=True):
                yield " ".join((new,report)if before else(report,new)),y
        yield from course[34*j+32:34*j+34]
