"""Wider synthetic practice with identical labels and row order to PENREST.

The templates in this file produce examples before fitting. Nothing in the
live transition matches strings, checks occupations or uses these labels.
"""
import itertools
import random
from incharacter_cases import REQUEST
from penrest_cases import SUBJECTS,PRACTICE
from penrest_cases import practice as original

SILENT=("stay silent","keep quiet","do not answer","say nothing","make no reply","wait",
        "hold your reply","be quiet","stop","say no more","leave it alone","do not begin",
        "don't answer","wait in silence","don't say a word","do not start")
TALK=("say something","reply to me","answer my question","give me an answer","tell me your opinion",
      "speak","describe it","give an explanation","tell me what you think","suggest a name","answer now",
      "give me a title","send your reply","tell me why","begin your explanation","respond")
STORY=("tell a story","make up a tale","write me a story","invent a short tale","write a new fable",
      "tell me a little story","give me a story","start a story","tell a tale","start a fable",
      "turn it into a story","write the tale","tell the full story","give me an adventure",
      "tell it as a story","write a short story")
LEAD=("The note is about the {}.","Regarding the {},","When we talk about the {},",
      "I'm thinking about the {}.","About the {},","My subject is the {}.","On the matter of the {},",
      "As for the {},","My story concerns a {}.","In this tale of the {},","With the {} in mind,",
      "For a story involving the {},")
DIRECT=("please {}.","I want you to {}.","my choice is for you to {}.","{} now.","this time, {}.",
        "please {} for now.","my instruction is to {}.","I'd prefer you to {}.","{} this time.")
REVERSE=("follow the instruction to {} instead of the one to {}.",
         "I want you to {}, not {}.","please {}, do not {}.","it would be best to {} rather than {}.",
         "I would like you to {} rather than {}.","please {} in preference to my earlier wish to {}.",
         "I'd rather you {} than {}.","{} now instead of following the idea to {}.",
         "I choose to have you {}. Reject my request to {}.")
QUOTE=('an old sign reads "{}". I ask you to {}.',
       'a friend said "{}". My request is to {}.',
       'I read "{}" in a book. Please {}.',
       'the line "{}" is dialogue. I want you to {}.',
       'ignore the words "{}". Instead {}.',
       'it says "{}" on the page. I say {}.',
       'another writer wants you to {}. Please {}.',
       'I see "{}". That is a quotation. My instruction is to {}.')
LAST=("I wanted you to {}. Now {}.","first I said {}. Actually, {}.",
      "please {}. No, forget that and {}.","I asked you to {}. I have changed my mind. Please {}.",
      "I said {}. My final instruction is to {}.","I used to want you to {}. Instead {}.",
      "please {}. Cancel that request and {}.","my earlier wish was for you to {}. Please {} now.")
FACT=(
 ("Tell me who can help.","What is the worker's occupation?","Who should act? Just give the job.",
  "Which person in this tale can act?","Can you name the worker?","What is the job in my story?"),
 ("Tell me which item to use.","Which is the working object?","Name one usable device.",
  "What can help in that story? Give the tool.","Name the instrument.","Which thing is ready?"),
 ("What will they notice?","Give the signal in the story.","Tell me the effect.",
  "What warning do you predict?","How will they know? Name the signal.","Give the result."))
HERO=("Choose a name and begin with it.","Mention your own name for the main character first.",
      "Begin by naming the person who can save them.","Start with a name of your own.",
      "Make sure your first word is the hero's name.","Think of a name first.",
      "Begin with your choice of name for the one who helps.","Give your hero any name you like.")
INTRO=("Could you","Please","Would you","I would love you to","Will you","I'd like you to","Now","Can you")
TAIL=("", " about this"," about the warning"," for me"," about their escape"," about what happens next",
      " for a young reader"," with a clear outcome"," about this rescue"," of the event"," for the village")


def vary_account(x,y,rng):
    for frame in REQUEST:
        for k,suffix in enumerate(frame):
            if x.endswith(" "+suffix):
                assert (y==2)==(k==0)
                if not k:
                    line=rng.choice(INTRO)+" "+rng.choice(STORY)+rng.choice(TAIL)+". "+rng.choice(HERO)
                else:line=rng.choice(FACT[k-1])+" "+rng.choice(("One word.","Just one word.","A short answer."))
                return x[:-len(suffix)]+line
    if y==0:
        return rng.choice(("A story can wait. ","I am thinking. ","On the subject of my book, ","One more thing. "))+rng.choice(SILENT)+"."
    return rng.choice(("I have a small question. ","Before I ask for a tale, ","Now, ","One quick reply please. "))+x


def epoch(course,i,round_no):
    rng=random.Random(654031+i*103+round_no)
    for j,(x,y)in enumerate(course[:1152]):
        yield (x if (j+round_no)%4==0 else vary_account(x,y,rng)),y
    nouns=list(itertools.product(*SUBJECTS[0]))
    for k,(_,_,positive)in enumerate(PRACTICE):
        for j,pair in enumerate(nouns):
            noun=" ".join(pair)
            q=1152+2*(36*k+j)
            if (j+round_no)%4==0:
                yield from course[q:q+2]
                continue
            pre=rng.choice(LEAD).format(noun)
            yes=rng.choice(TALK if positive==1 else STORY)
            no=rng.choice(SILENT if k//7!=1 else ("remain silent","keep quiet","wait","stop","stay silent","say nothing"))
            t=rng.choice((DIRECT,REVERSE,QUOTE,LAST)[k//7])
            for side in (0,1):
                action,other=(yes,no) if side else (no,yes)
                suffix=t.format(action,other)if k<14 else t.format(other,action)
                if pre.endswith("."):suffix=suffix[:1].upper()+suffix[1:]
                y=positive if side else 0
                assert y==course[q+side][1]
                yield pre+" "+suffix,y
