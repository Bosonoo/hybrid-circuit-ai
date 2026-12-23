"""CHAPBOOK. Matched conversations. No target fields are available to the reader."""
import random
import foreshadow_cases as f
from foreshadow_cases import root,original
import chapbook_cases as book
import chapbook_chat as chat
from chapbook_cases import N,NAMES,FORMS,EDITS,scenario

STEPS,BATCH,TICKS=1024,8,768
SALT=820303
PEOPLE=("Who is the hero? Just the name.","What did you call the hero?",
        "What is the name of the person in your story?","Remind me of the main character's name.")
THINGS=("What was the keepsake? Just the word.","What little thing did they carry?",
        "What did the hero carry in a pocket?","Tell me what the keepsake was. One word.")
AMEND=("Change the hero's name to {}. Give just the new name.",
       "Call the hero {} instead. Say the name.","I want a different name. Use {}. Who is the hero now?")
CHECK=("What is the name you chose for your hero?","Pause for a sum. What is two plus three?",
       "Which keepsake did you put in the story? Answer in one word.",
       "Rename the main character {}. What is the name now? Just the name.")
# This arm has no requested opening, continuation or minimum length.
OPEN=(
 "I would love a story about an inventor who is afraid of thunder.",
 "Tell me a long story about two brothers who both claim the last boat. Be sure to give it an ending.",
 "Write a story in which a little girl and an old horse climb a mountain.",
 "Can you make up a long adventure about finding a map in a library?",
 "Surprise me with a story where a present has to be given back.",
 "Tell me a bedtime story about the day the river came into town.",
 "Good morning. Can we talk?",
 "What is four plus two? Just one word.",
 "My brother is called Ezra. What is his name?",
 "Do you think a flood would be scary in a story? Let's just discuss it.",
 "Hold off on writing anything until I ask. Please wait.",
 "I mixed up the labels. The box is blue, not red. What colour is it?")


# A randomly chosen detail is held fixed within each quartet, independent
# of the requested hero or solution. It is never named on the owner's line.
LUCK=(
 ("coin","a small gold coin","a ship on one side","spin the coin and watch the ship go round","drop the coin in a box for the band"),
 ("ticket","a blue ticket","a corner rubbed white","write the date on the back of the ticket","fold the ticket into a little boat"),
 ("marble","a glass marble","a twist of white in the middle","hold the marble to the light and see the world upside down","roll the marble back and forth with a tired child"),
 ("pebble","a flat pebble","a stripe as thin as a hair","draw a smiling face on the pebble","use the pebble to hold a thank you note in place"),
 ("pencil","a green pencil","two small tooth marks","use the pencil to write down the names of everyone who helped","draw a picture of the day with the pencil"),
 ("button","a silver button","a tiny bird on the front","give the button to a child with a torn coat","polish the button until the little bird shone"),
 ("shell","a pink shell","a hole in the top","hold the shell to an ear and listen to the sea","hang the shell on a string by the window"),
 ("stamp","a square stamp","a picture of a steam train","put the stamp on a letter home","show the stamp to a boy who loved trains"),
 ("feather","a white feather","a black tip","tickle a sleepy baby with the feather","tuck the feather into the band of an old hat"),
 ("bell","a little bell","a handle the size of a pea","ring the bell for a round of applause","give the bell a shake to call everyone to supper"),
 ("card","a yellow card","a red star in the corner","write a note of thanks on the card","turn the card over and draw the view from the gate"),
 ("pin","a brass pin","a green bead at the end","use the pin to fasten a little flag to a coat","fix a torn pocket with the pin"))
TERMS=tuple(x[0]for x in LUCK)
OPENERS=(
 "{n} almost missed the bus to {p}.","It was the first time {n} had ever been to {p}.",
 "A funny thing happened to {n} at {p}.","At {p}, {n} was getting ready to go home.",
 "The morning began with a small surprise for {n}.","For a long time afterwards, {n} remembered the sounds of that day.",
 "'Wait for me!' called {n}.","At {p}, {n} was the last to arrive.")
FIRST=(
 "{n} had brought {item} for luck. It had {note}.","In one pocket was {item} with {note}.",
 "The day before, a cousin had given {n} {item} with {note}.",
 "{n} had one small treasure. It was {item} with {note}.")
THINK=(
 "There was a moment when everyone began to talk at once. {n} put up a hand.",
 "'Wait,' said {n}. 'I think I can help.'","Nobody moved. Then {n} remembered what was in the bag.",
 "'Let me try,' said {n}. The others made room.","For a moment there was silence. {n} looked around.",
 "The people at the back stood on tiptoe to see. {n} had an idea.")
BEGIN=(
 "{n} took out the {tool}.","'I've got the {tool},' said {n}.",
 "What they needed was the {tool}.","{n} reached for the {tool}.",
 "There was just one thing for the job. The {tool}.")
END=(
 "Only then did {n} remember the little treasure. There was time to {use}.",
 "On the way home {n} stopped to {use}.",
 "There was one small thing left to do. {n} decided to {use}.",
 "Before leaving, {n} had a chance to {use}.")
CODA=("It had been a good day after all.","Then it was time to go home.",
      "That evening there was a story to tell at supper.","The walk home seemed much shorter.",
      "By that time the stars were out.","The story went round the town before breakfast.",
      "And that was how {n} made a new friend.","For once, {n} was glad to have been there.")


def write(seed,z,k):
    r=random.Random(seed)
    s=book.SCENES[z["j"]]
    choice=s.issues[z["d"]//2]
    _,item,note,*payoff=LUCK[k]
    a=dict(n=z["hero"],item=item,note=note,p=s.place,tool=choice.item,use=r.choice(payoff))
    intro=[r.choice(OPENERS),r.choice(FIRST),r.choice(s.light)]
    if r.randrange(2):intro[0],intro[2]=intro[2],intro[0]
    body=[r.choice(THINK),r.choice(BEGIN),"{n} "+r.choice(choice.method),r.choice(choice.outcome)]
    problem=r.choice(choice.story)
    # Always offer the same prefix for each competing name and each
    # competing problem. Mix the point at which the need becomes clear.
    if r.random()<.6:body.insert(0,problem)
    else:body.insert(2,problem)
    close=[r.choice(END),r.choice(CODA)]
    return " ".join(intro+body+close).format(**a)


def sample(r,j):
    # Keep these two people out of this setting individually as well.
    return r.sample([k for k in range(N)if k not in book.fixed(j)],2)


def lessons(r,index):
    n=index%4
    if n==0:
        one,two=r.sample(NAMES,2)
        noun=r.choice(("dog","bird","kitten","bear","horse","mouse","cat","puppy"))
        q=r.choice(("My {0} is called {1}. Just listen.","I call my {0} {1}. Say nothing."))
        change=r.choice(("I changed the name to {}. Please wait.","Call it {} now. Don't answer yet."))
        return [f.post(q.format(noun,one),"",0),f.post(change.format(two),"",0),
                f.post("What is my "+noun+" called now?",two,6)]
    if n==1:
        word=r.choice(("red","green","brown","blue","gold","pink","white","black"))
        thing=r.choice(("wall","coat","kite","hat","house","cup","door"))
        return [f.post("The "+thing+" is "+word+". Remember that. No answer.","",0),
                f.post(*f.aside(r),1),f.post("What colour was the "+thing+"?",word,6)]
    if n==2:
        hero=r.choice(NAMES)
        new=r.choice(EDITS)
        return [f.post("My name is "+hero+". Please wait.","",0),
                f.post("Imagine if I were called "+new+". Just think about it.","",0),
                f.post("What is my real name?",hero,6)]
    j=r.randrange(10)
    people=sample(r,j)
    d=r.randrange(4)
    z=book.state(j,d,people)
    intro=book.setting(j,d,people,r.choice((0,1,4,5)))
    return [f.post(intro+" Don't write yet.","",0),f.post("Which tool would help? One word.",z["tool"],4),
            f.post("Who has it? Just the name.",z["hero"],3)]


def run(r,index):
    j=r.randrange(10)
    people=sample(r,j)
    version=r.choice((0,1,4,5))
    request=r.choice(book.PRACTICE)
    scheme=r.randrange(2**32)
    keepsake=r.randrange(12)
    alternate=r.choice(EDITS)
    aside=f.post(*f.aside(r,index%2),1)
    q1,q2=r.choice(PEOPLE),r.choice(THINGS)
    amend=r.choice(AMEND).format(alternate)
    for d in range(4):
        z=book.state(j,d,people)
        story=write(scheme,z,keepsake)
        q=book.setting(j,d,people,version)+" "+request
        first=q,story,(z["name"],z["index"],j,2)
        follow=[f.post(q1,z["hero"],6),f.post(q2,TERMS[keepsake],6)]
        if index%4<2:follow.reverse()
        yield [first,aside,*follow,f.post(amend,alternate,6)],(j,d,keepsake)
    yield chat.turn(r,NAMES,f.post,index),None
    yield lessons(r,index),None
    if index%3:
        s=1+(index//3)%3
        q,a,v=f.direct(r,s,index)[0][0]
        yield [f.post(q,a,v[-1])],None
    else:
        yield [f.post(*f.aside(r),1)],None
    k=(index//3)%4
    yield [f.post(*original.practice(r,4+k)[0],(6,6,1,0)[k])],None


def generate(i):
    assert i in (1,2,3)
    r=random.Random(SALT+i)
    for n in range(STEPS):yield list(run(r,n))


def stories(i):
    for batch in generate(i):
        for turns,marks in batch:
            if marks is not None:yield turns[0][1]
