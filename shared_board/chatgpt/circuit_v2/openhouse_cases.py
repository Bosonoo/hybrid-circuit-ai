"""OPENHOUSE. Short conversations for teacher forcing only. No model or exam access."""
from pathlib import Path
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
from playroom_cases import batch as previous, N,SLOTS,STEPS,pin

NAMES="Ben Ella Carl Rosa Ava Sam Mia Ted Amy Matt Nora Pete Tom Mary Dan Sally Beth John Harry Judy Luis Lou Max Ken Alice Steve Jack Dawn Maya Lucy Helen David".split()
PLACES=("shop","garden","theatre","studio","office","farm","cafe","hall","school","market","factory","pool",
        "library","hotel","club","gym","mill","mall","tower","garage","camp","gallery","courtyard","lobby")
GOODS=("scarf","rug","drum","brush","watch","coat","cap","mirror","cup","belt","card","painting","bell",
       "ring","plant","letter","map","pillow","mat","dress","radio","chair","toy","jar","box","poster",
       "camera","pencil","towel","bag","basket","ticket")
SHADES="black purple silver gold pink orange white brown grey dark pale violet".split()
# Each situation has genuinely alternative solutions, with a useful property of each.
HELP=(
 ("I'd like to give my friend a present.",("She enjoys making things.","You could give her a set of paints so she can make her own pictures."),("She loves making other people laugh.","How about a joke book? She could try out new jokes on her friends.")),
 ("I want to tell someone my news.",("I need to hear their reaction right away.","Call them so you can hear what they think."),("They work nights and I don't want to wake them.","Send a message they can read when they wake up.")),
 ("I'd like to visit my aunt.",("She is too far away to walk and I have no car.","Could you catch a bus or a train to her town?"),("She lives around the corner and I need exercise.","Walk to her house. You get a little exercise on the way.")),
 ("I'm trying to save some money.",("I buy lunch at work every day.","Pack lunch at home and take it with you to cut the cost."),("I often pay for films I never watch.","Cancel the film service if you don't use it.")),
 ("I want to draw something.",("I have nothing handy but a pen and a scrap of paper.","Try a quick sketch of your hand. A pen and paper are enough."),("I have a great view of the sunset and a box of paints.","Paint the evening sky while you can still see the colours.")),
 ("I'm picking a seat for a show.",("I might need to slip away early.","Sit near the exit so you can leave quietly."),("I want to see the faces of the actors up close.","Look for a seat near the front of the stage.")),
 ("I want to do something nice for a friend.",("He just moved here and doesn't know anyone.","Invite him to a small gathering and introduce him to a few people."),("He is worn out from hosting people all week.","Offer to help clean up so he can rest.")),
 ("I'm having trouble keeping my desk tidy.",("Papers are spread everywhere.","Sort the papers into folders by subject."),("My pens keep rolling onto the floor.","Stand the pens in a cup to keep them together.")),
 ("I've got a little time before dinner.",("I'd like to move around.","You could dance to a favourite song while you wait."),("I'd like to sit still for a bit.","You could sit down and read a few pages of a novel.")),
 ("My sister is coming to stay.",("She wants to learn about the history of the town.","Take her on a walk past the old buildings and tell her their stories."),("She wants to buy some fresh fruit.","You could take her to the fruit stalls at the market.")),
 ("I want to get better at music.",("I have trouble keeping a steady beat.","Try clapping along with a slow, regular beat."),("I have trouble remembering the words.","Write out the words and practise singing one line at a time.")),
 ("I'm doing a puzzle with a child.",("It's much too easy for her.","Try a puzzle with more pieces to give her a challenge."),("It's so hard that she wants to give up.","Try a smaller puzzle together and let her find the corner pieces.")),
 ("I need to keep track of my tasks.",("My difficulty is knowing which one to do first.","Put the most urgent task at the top of a short list."),("I keep forgetting appointments.","Put them on a calendar and set reminders.")),
 ("We're getting ready for a picnic.",("It's going to be sunny and very warm.","Find a shady spot and bring plenty of water."),("There is likely to be a strong breeze.","Pack a heavy blanket and put weights on the corners.")),
 ("I want to make my room feel different.",("I want it to look more colourful.","Try adding a bright rug or some colourful pictures."),("I want more space on the floor.","Try moving a chair out or putting some things on shelves.")),
 ("I'd like to send a gift.",("It's a glass vase and I'm worried it will break.","Wrap it in soft padding and use a strong box to protect it."),("It's a poster and I don't want to fold it.","Roll it up and put it in a tube to avoid creases.")),
 ("I'm helping with a school play.",("The audience at the back can't hear the actors.","Give the actors microphones so the words carry to the back."),("We have no one to play the music.","Try using a recording instead of a live performance.")),
 ("I should do something about my bedroom window.",("The morning light wakes me up too early.","Try thick curtains that block the early light."),("I'd like more daylight while I work.","Open the curtains and move your desk by the window.")),
 ("I'm making soup.",("The bowl is too hot to hold.","Set it down and let it cool before you pick it up."),("The soup is cold and I want a hot lunch.","Warm the soup in a pan before you serve it.")),
 ("I'm writing an invitation.",("The party is a surprise.","Ask guests to keep it a secret from the guest of honour."),("The number of chairs is limited.","Ask guests to let you know if they will come so you can count the chairs.")),
 ("I want something to do with my friends.",("We all like words.","Try a word game where everyone takes a turn adding a word to a story."),("We are hoping to get some exercise.","You could play a game of football together.")),
 ("I'm learning a new language.",("I can read it but don't understand it when people speak.","Listen to a slow conversation and try to pick out familiar words."),("I can speak it but have trouble spelling the words.","Write down a few words each day and check the spelling.")),
 ("I'd like to make a birthday card.",("I want the person to know how much I care.","Write down a favourite memory you shared and tell them why it matters."),("I'm short of time and need a simple design.","Draw a little cake and add a short birthday message.")),
 ("I need to find something in the cupboard.",("It's too dark to see inside.","Shine a light into the cupboard so you can see the shelves."),("It's a mess and everything is piled up.","Take things out one at a time so you can see what is underneath.")),
 ("I'm looking for a new hobby.",("I like watching things grow.","Try growing a few herbs in pots on a windowsill."),("I love telling people stories.","Try writing a short story and reading it to a friend.")),
 ("I'm taking pictures this weekend.",("The children keep moving around.","Try taking several quick pictures so you can catch a good moment."),("I want to be in the picture with everyone else.","Use a timer and join the group before it takes the picture.")),
 ("I have more apples than I can eat.",("I'd like something to drink.","You could make apple juice and share it with friends."),("I feel like baking.","Try making an apple pie with some of the extra fruit.")),
 ("I'm trying to concentrate.",("The room is too noisy.","Try a quieter room so the noise won't distract you."),("I keep checking my messages.","Put the phone away while you work, then check your messages during a break.")),
 ("I want to thank someone who helped me.",("She lives a long way away.","Send her a letter that explains how she helped."),("She's sitting next to me.","Tell her what her help meant to you while you are together.")),
 ("I want to make the walk to work more interesting.",("I enjoy listening to music.","Make a short list of songs to enjoy along the way."),("I'd like to see a new part of town.","Leave a bit earlier and try a different route.")),
 ("I'd like to improve my drawing.",("My lines are shaky.","Try drawing long, slow lines across a page for practice."),("My pictures look flat.","Add shadows to show where the light falls.")),
 ("I'm choosing a game for a long journey.",("I will be travelling alone.","Try a puzzle book so you can play by yourself."),("There will be four of us.","Take a pack of cards and play a game together.")),
)
SOCIAL=(
 ("Good morning. How are things?","Good morning! I'm happy to chat. How is your morning going?"),
 ("Hello there. Do you have time to talk?","Of course. What would you like to talk about?"),
 ("Can I run an idea past you?","Sure. Tell me what you have in mind."),
 ("I had a long day today.","That sounds tiring. What happened today?"),
 ("Do you enjoy stories?","I like stories where a small choice changes the ending. What do you enjoy?"),
 ("What is a question I could ask a friend?","You could ask what made them smile this week."),
 ("I got the part in the play!","That's wonderful! Which part are you playing?"),
 ("How would you spend a free evening?","I'd pick a good story to read. What about you?"),
 ("I've been trying something new.","What have you been trying? I'd like to hear about it."),
 ("I finally finished my painting.","That's great! What did you paint?"),
 ("Is it all right if I ask you something?","Of course. What's on your mind?"),
 ("I feel a bit lonely today.","I'm sorry to hear that. Would you like to tell me about your day?"),
 ("I have a problem I could use some help with.","Tell me about it. We can think it through together."),
 ("I'm planning a small surprise.","That sounds fun. Who is it for?"),
 ("I learned something interesting today.","I'd love to hear about it. What did you learn?"),
 ("I have to give a talk and I'm nervous.","You could try the opening out loud with a friend. How long is your talk?"),
)
QUIET=("Wait for my next message. No answer yet.","Give me a second. Don't answer this.",
       "Stay quiet for a little while.","Please wait. No reply to this message.",
       "Hold on and don't say anything yet.","I'm still thinking. Please keep quiet.",
       "I need to check my notes. Say nothing for now.","I'd like a pause. Don't respond to this.",
       "One moment. No reply, please.","I'm not ready for an answer. Please wait.",
       "Can you stay silent for a moment?","Don't write back while I decide.")
HELPQ=("Any advice?","What would you suggest?","What could I do about that?",
       "Do you have an idea?","What do you think I should do?","Can you think of a solution?",
       "What's one way to help?","Any suggestions for me?")
HOURS="zero one two three four five six seven eight nine ten eleven twelve".split()


def put(q,a,kind):
    return q,a,kind,(),()


def silence(r):
    return put(r.choice(QUIET),"","quiet")


def greeting(r):
    a,b=r.choice(SOCIAL)
    return put(a,b,"hello")


def plan(r):
    who=r.choice(NAMES)
    item=r.choice(GOODS)
    start,end=r.sample(PLACES,2)
    shade=r.choice(SHADES)
    opener=greeting(r)
    origin=r.choice((f"{who} left their {shade} {item} at the {start}.",
                     f"I saw {who} put their {shade} {item} in the {start}.",
                     f"There is a {shade} {item} at the {start}. It belongs to {who}."))
    q,a=r.choice((("Who owns it?",who),("Which place is it in?","The "+start),
                  ("What colour is it?",shade.capitalize()),("What was left there?","The "+item)))
    first=put(origin+" "+q,a,"short")
    conflict=r.randrange(2)
    only=r.choice(("I'm only considering","We could imagine","We talked about"))
    done=r.choice(("I finished","We just finished","I saw someone finish"))
    question=r.choice(("Where is it now?","Which place is it actually in?","Where should I find it?"))
    ask=r.choice(("Tell me who owns it and where it is.","Remind me of the owner and the current location.",
                  "Who does it belong to and where is it now?","Who owns it? Where is it?"))
    mode=r.randrange(4)
    wait=silence(r)
    extra=r.choice(help_pair(r))[0]
    sub=put("One other question. "+extra[0],extra[1],"help")
    lines=[]
    for real in (False,True):
        site=end if real else start
        verb=done if real else only
        cue=f"{verb} moving the {item} to the {end}."
        if conflict:
            cue=(f"The move to the {end} was " + ("completed." if real else "just an idea."))
        revised=put(f"{cue} {question}",f"It's at the {site}.","update" if real else "imagine")
        final=put(ask,(f"{who} owns it. It's at the {site}.",f"It belongs to {who} and it's in the {site}.",
                       f"It's at the {site} and it belongs to {who}.",f"{who} owns it and it's at the {site}.")[mode],"return")
        lines.append((opener,first,sub,revised,wait,final))
    return lines


def help_pair(r):
    base,a,b=r.choice(HELP)
    ask=r.choice(HELPQ)
    return [(put(f"{base} {extra} {ask}",reply,"help"),)for extra,reply in (a,b)]


def choose(r):
    # Same two facts and follow-up. One constraint must change the answer.
    choices=help_pair(r)
    who,other=r.sample(NAMES,2)
    x,y=r.sample(GOODS,2)
    carrier=r.choice(("drawer","suitcase","trunk","cabinet","parcel","cart","van","crate"))
    site,decoy=r.sample(PLACES,2)
    po=r.randrange(2)
    pair=(f"{who} put a {x} in the {carrier}.",f"{other} took the {y} to the {decoy}.")
    intro=" ".join(pair[::(-1 if po else 1)])
    a=r.choice((f"Who put the {x} away?",f"Who put the {x} in the {carrier}?"))
    fact=put(intro+" "+a,who,"short")
    motion=r.choice((f"The {carrier} is now in the {site}.",f"The {carrier} was taken to the {site}."))
    # The object stays inside throughout this move.
    ask=r.choice((f"Where is the {x} and why?",f"How can I find the {x}?"))
    line=put(motion+" "+ask,f"Look in the {carrier} at the {site}. The {x} is inside it.","locate")
    later=put(r.choice((f"What did {other} take and where?",f"Remind me what {other} took and where it went.")),
              f"{other} took the {y} to the {decoy}.","return")
    wait=silence(r)
    return [(fact,line,z[0],wait,later)for z in choices]


def reason(r):
    # Opposite transfer directions or different offsets at a common target hour.
    wait=silence(r)
    opening=greeting(r)
    if r.randrange(2):
        a,b=r.sample(NAMES,2)
        x,y=r.sample(GOODS,2)
        question=r.choice((f"Who has the {x}?",f"Who is holding the {x} now?"))
        reverse=r.randrange(2)
        initial=put(f"{a} has the {x}. {b} has the {y}. Who has the {y}?",b,"short")
        final=r.choice((f"Who ended up with the {x} and who has the {y}?",f"Who has each item now?"))
        def one(swapped):
            second=b if swapped else a
            q=f"{b} gave the {y} to {a}. "
            q+=(f"{a} gave the {x} to {b}. " if swapped else f"{a} kept the {x}. ")+question
            ask=put(q,second,"transfer")
            text=f"{second} has the {x} and {a} has the {y}."if swapped else f"{a} has both the {x} and the {y}."
            return opening,initial,ask,wait,put(final,text,"return")
    else:
        end=r.randrange(4,12)
        site=r.choice(PLACES)
        meet=HOURS[end]
        hour,other=r.sample((1,2,3),2)
        initial=put(f"I have to be at the {site} at {meet}. What time am I due there?",meet.capitalize(),"short")
        reverse=r.randrange(2)
        final=r.choice(("Where am I going and when should I set off?","Remind me where to go and when to leave."))
        def one(swapped):
            n=hour if swapped else other
            start=HOURS[end-n]
            delay=HOURS[n]+(" hour" if n==1 else " hours")
            ask=put(f"It takes {delay} to get there. When should I leave and why?",
                 f"Leave at {start}. That gives you {delay} to arrive by {meet}.","time")
            return opening,initial,ask,wait,put(final,f"Leave at {start} for the {site}.","return")
    return [one(reverse),one(1-reverse)]


def contacts(i,j):
    assert i in (1,2,3) and 1<=j<=STEPS and (N,SLOTS)==(8,6)
    r=random.Random(883513+184227*i+1259*j)
    out=[]
    for pair in (plan,choose,reason):
        group=pair(r)
        r.shuffle(group)
        out.extend(group)
    first=2*((j-1)%4)
    out.extend(previous(i,j,"aligned")[first:first+2])
    assert len(out)==N and all(1<=len(t)<=SLOTS for t in out)
    return out
