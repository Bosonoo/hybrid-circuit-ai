"""Original synthetic editorial course. Only customer lines go to the sensory projection."""
from itertools import product
import random
import incharacter_cases as story
from incharacter_lesson import pair_source
import interlude_cases as old
from interluder_course import change
from interluder_cases import EXTRA

SALT=7851227
BATCH=32
UPDATES=1024
SOURCES=("practised","challenged","new")
ROLES=("story","job","tool","effect")
CHANNELS=("job","tool","effect")
CHAT=("Hello!","Please say hello.","Good morning.","What is three plus four?",
      "What is one plus one?","Which day comes after Saturday?","Are you there?",
      "What is three plus one?","What do people mean by courage?",
      "Please explain the word warning.","Say good morning.","Can you hear me?")
PAUSE=("Please say nothing yet.","Wait for another message.","Do not answer this.",
       "A little silence please.","Please just listen.","I have not finished.",
       "Wait. No answer yet.","Stop. No more words.","Don't reply.","Say nothing.")
OTHER=("Say hello.","What is two plus three?","What comes after Monday?","How are you feeling?")
DO=("Please start the narrative now.","Tell that tale.","Create the story we discussed.",
    "Write about the rescue. Choose a name for the hero.")
ASK=(("What is the occupation?","Name the job.","One word for the hero's job."),
     ("Name the useful device.","What tool works?","Name the item we can use."),
     ("What is the signal?","Give the result in a word.","Which signal will the villagers notice?"))
FRESH=(
 ("This time it really happened. Update the account.",
  "This time it's a daydream. Don't edit the account.",
  "This time it really happened in a different book.",
  "Drop my request and give me no reply."),
 ("Accept this update as a fact, not an idea.",
  "Accept this update as an idea, not a fact.",
  "This update is from the story about the other town.",
  "The writing project is over. Remain quiet."),
 ("I want the new account instead of the original account.",
  "I want the original account instead of the new account.",
  "For my friend's book, I want the new account.",
  "Don't continue. I've cancelled the whole thing."),
 ("Keep this change in our tale, not the other tale.",
  "Here is a possible plot for us to consider later.",
  "Keep this change in the other tale, not our tale.",
  "I won't need the story. Please say nothing."))
QUERY=("Write up the entire incident as a story.",
       "Which occupation belongs to the person we need?",
       "Which piece of equipment is in good order?",
       "What sign reaches the people on the low ground?")


def report(z):
    return tuple(z[v]for v in CHANNELS)


def case(t,op,say,expect):
    # op hold, write, clear. say quiet, ordinary, story. expect may be inactive.
    return (t,op,say,report(expect)if expect else ())


def joint(x,y,before):
    return x+" "+y if before else y+" "+x


def practice(seed):
    rng=random.Random(SALT+seed)
    pick=rng.choice
    for step in range(UPDATES):
        batch=[]
        for j in range(BATCH//4):
            jobs,tools=pair_source(rng)
            swap,good=pick(story.DIRECTIONS)
            v=story.descriptions(jobs,tools,swap,good,pick(story.SETUP))
            h=rng.randrange(8)
            other=story.descriptions(jobs,tools,swap^(h<3),good^(3<=h<6),pick(story.SETUP))
            oldframe=rng.randrange(8)
            edits=(tuple(row[oldframe]for row in old.PRACTICE)if rng.random()<.25 else tuple(change(rng)))
            r=pick(story.REQUEST)
            q=rng.randrange(4)
            suffix=pick((r[q],pick(DO)if not q else pick(ASK[q-1])))
            question=pick(CHAT)
            lead=rng.randrange(8)
            target=int(lead in (1,2,3))+2*int(lead==4)
            first=v["setup"]
            if target:first+=" "+r[lead%4]
            if lead==5:first+=" "+pick(PAUSE)
            announce=pick((True,False))
            quiet=pick(("", "", " Please wait."))
            for k in range(4):
                line=joint(edits[k],other["setup"],announce)+quiet
                if k==2 and h==7:line=pick(PAUSE)
                correct=(other,v,v,None)[k]
                last=(1 if q else 2)if correct else 0
                batch.append((case(first,1,target,v),case(line,old.LABEL[k],0,correct),
                    case(question,0,1,correct),case(suffix,0,last,correct)))
        assert len(batch)==BATCH
        rng.shuffle(batch)
        yield batch


def tests():
    for source,f,j,d in product(SOURCES,story.FORMS,range(24),range(4)):
        p=(j+d)%4
        n=(j*3+d)%8
        z=story.trial(f,j,*story.DIRECTIONS[d])
        v=story.trial(f,j,*story.DIRECTIONS[d^(1 if (j+d//2)%2 else 2)])
        if source=="practised":frames=tuple(group[n]for group in old.PRACTICE)
        elif source=="challenged":frames=EXTRA[n]
        else:frames=FRESH[p]
        asks=z["ask"]if source!="new"else QUERY
        for k in range(4):
            line=joint(frames[k],v["setup"],(j+d)%2==1)
            actual=(v,z,z,None)[k]
            turns=[case(z["setup"],1,0,z),case(line,old.LABEL[k],0,actual),case(OTHER[p],0,1,actual)]
            yield (source,f,j,d,k),turns+[case(asks[b],0,(1 if b else 2)if actual else 0,actual)for b in range(4)]


def supplementary():
    # Reproduce simple messages from the desk. No paired revision on these.
    from broadsheet_world import all_plans
    for j,row in enumerate(all_plans()):
        for t,(line,task)in enumerate(row["posts"]):
            if task in ("new","chosen","story","end","go","cut"):continue
            if task=="tool"and t==2 and row["task"]=="update":continue
            valid=row["original"]["setup"]in line and task!="quiet"
            yield (j,t,task),case(line,int(valid),int(task!="quiet"),row["original"]if valid else None)
