"""SOURCEVIEWR. Training visits, alternative cue wording and position lessons."""
from itertools import product
from random import Random
import foreshadow_cases as practice
from sourceview_cases import questions,section,VIEW,deck as old_deck
from incharacter_cases import JOBS
import lampdesk_cases as lamp

SEED=3560127
# Nonspecific, abbreviated and explicit questions. Vary confidence in
# actual free responses without filtering or balancing on success.
SELF=(("Repeat the name.","What was your hero's name?","Just the name again.",
       "Who warned them? Name only.","Give me the name you used."),
      ("What was the main character's name?","Who was your main character?",
       "What name is your story about?","Tell me what you named the person.",
       "Which name did you make up for the rescuer?"),
      ("What do you call the hero in your tale?","What did you name your hero?",
       "Tell me the name you picked for your character.",
       "Please remind me of your character's name.","How did you name your hero?"),
      ("What was the character called in the tale?","What is your lead called?",
       "Who did you write about?","Who was at the start of your story?",
       "Your choice for the rescuer's name?"))
LATER=("Hi.","Please greet me.","Hello.","How are you today?","Thanks for your help.")
ORDINARY=("Do not reply.","Remain silent.","Please stop and wait.","Say hi.","Hold your reply.",
       "We can talk more later.","I want no further writing.","Hey there.","Keep your page blank.",
       "Write nothing yet.","Don't say anything.","Don't repeat the name.","Do not name anyone.",
       "Make up a story about a traveller.","Begin a story with a name.","Start writing a short tale.",
       "No messages.","Leave that story alone.","How much is two plus two?")
FACT=("What job do they do?","Tell me their occupation.","Who is able to warn everyone? Give the job.",
      "Which trade would help?","Which worker has a useful item?","Name the person's job.",
      "Which item will work?","What can they use for the warning?","Name their tool.",
      "What equipment can warn the village?","Which item is ready?","Which tool isn't broken?",
      "What sort of signal should they expect?","Tell me what reaches them. Name the signal.",
      "What will be heard?","Which warning signal?","Give me the type of signal.")
MORE=("They knew {b}.","While {b} stayed at home,","Last winter {b} moved house.",
    "{b} arrived early.","Away went {b}.","Back then, {b} was tired.","Come here, {b}.","Except for {b},")
TEXT=("{a} the {job} rang the bell.","{a} was the {job} from town.",
    "{a} became a {job} on the other side.","{a}, a {job} from the coast, ran.",
    "{a} was a good {job}.","{a} was the only {job} left.",
    "{a}, the {job}, came to help.","{a} worked as a {job} in town.",
    "{a} did the work of a {job}.","{a} earned money as a {job}.")
PRE=("In the rain","That afternoon","One day","Suddenly","Down the road","It was spring.","At home","","","")


def fresh(i):
    return ["".join(s).capitalize()for s in product(("da","mu","xe","ge","pu","ky","lo","ma"),
                ("me","to","ru","le","na","mi","je","ri"),("r","n","v","t","s","m","p","d"))]


def wording(i):
    forbidden={q for f in lamp.SERIES for p in lamp.panels(f)[:4]for q in questions(p).values()}
    assert not set(sum(SELF,())+ORDINARY+FACT)&forbidden
    rng=Random(SEED+i)
    for b in range(8):
        trial=[]
        for j in range(12):
            source=practice.worlds(rng)[rng.randrange(4)]
            who,job=rng.choice(practice.ASKS)[:2]
            intro=source["setup"]+" "
            after=bool(b%2)
            prompt=[intro+job,rng.choice(LATER),who]if after else[intro+who]
            query=[rng.choice(group)for group in SELF]
            trial.append((prompt,rng.choice(LATER),query))
        yield trial


def opening(i):
    names=fresh(i)
    held=old_deck(i,True)
    ban={section(t)[0][k]for t,a,b in held for k in (a,b)}
    assert len(names)==len(set(names))==512 and not set(names)&ban
    rng=Random(SEED+99+i)
    for j in range(1024):
        a,b=rng.sample(names,2)
        kind=rng.choice(JOBS)[0]
        raw=rng.choice(TEXT).format(a=a,job=kind)
        part=rng.choice(MORE).format(b=b)
        body=(part,raw)if j%2 else (raw,part)
        shot=" ".join((rng.choice(PRE),*body)).strip()
        seen,_=section(shot)
        assert seen.count(a)==seen.count(b)==1 and len(shot)<=VIEW
        yield shot,seen.index(a),seen.index(b)
