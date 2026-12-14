"""Further Q1R exam. Written after the practice generator was frozen at 95658cf."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from social_panels import (HELD,SOCIAL_HELD,CODES,check,text_id,fixed_lines,
                           everyday,panel,SETS,B,cases as old_cases)
from social_course import ACTS
from varied_words import expand_all,everyday as training
from varied_fit import ORDERS
from lessons import Q,A,words,load_json,WORK
from project import Spoken
from blend_check import SALT as LAST
from silent_night import fingerprint

SALT = 442837
ORDER = (0,1,6,7,2,3,4,5,9,8,10,11)
FRESH = {
    "hello":(
        "Hello there, fancy a chat?","Hello, is somebody here?","Hi, have you got a moment?",
        "Hey, I'd like some company.","Hi there, may I come in?","Hello to you!"),
    "user":(
        "Hello, you can call me {x}.","I'm {x}, by the way.","The name to use for me is {x}.",
        "Most folks call me {x}.","It's {x} here.","Call me {x} from now on."),
    "animal":(
        "Oh, I have a {p}. Its name is {x}.","The {p} in my house is named {x}.",
        "My {p} has a name, {x}.","We named our {p} {x}.",
        "My {p} is called {x}, by the way.","{x} is the name we gave our {p}."),
    "visitor":(
        "The pet I brought in is my {p}.","I've just walked in with my {p}.",
        "Guess what, my {p} is here.","My {p} has turned up.","My {p} came in with me today.",
        "Right now my {p} is next to me."),
    "together":(
        "A hello for the two of us, please.","Please say hi to each of us by name.",
        "Will you say hello to both me and my pet?","Greet me together with my pet.",
        "Would you mind greeting us both?","Now say our two names in a greeting."),
    "options":(
        "Let's do something. What could it be?","What should the three of us try?",
        "Can we have a list of activities?","Give me some ideas for our game.",
        "What are our choices today?","What shall we do for fun?"),
    "choice":(
        "What I'd like is to {a}.","Could we all {a} together?","I want us to {a} today.",
        "I've decided we should {a}.","Let's {a}, shall we?","We could always {a}."),
    "join":(
        "Can my little pet get involved?","Any chance my pet can join us?",
        "Do you mind if my pet joins in?","Can we have my pet do that as well?",
        "Can my pet be in it with us?","Is there room for my pet to join too?"),
    "other":(
        "And could my other pet join us?","Would that work with the other one too?",
        "My other pet would like to join. Can it?","Could my other pet do the same?",
        "How about including the other pet?","Can we do it with the other one as well?"),
    "remember":(
        "What kind of pet did I bring and what is its name?","Who was here in person?",
        "Can you tell me which pet came with me?","Which pet was my visitor today?",
        "Which one came in with me?","What pet did I have here and what was its name?"),
    "bye":(
        "Well, time to head home. Bye!","Goodbye and thanks for today!","I've got to leave you now.",
        "I guess I'll be going.","That's all for now. Bye!","See you next time!"),
}

SMALL = (
    ("Morning, how are things?","Good morning to you today.","Hello, what a morning!",
     "Good morning from me."),
    ("Here I am to say good afternoon!","A good afternoon to you.","Afternoon, how are you?",
     "Good afternoon again."),
    ("I'm heading to bed.","Good night, sleep tight.","Right, I'm off to sleep.",
     "I'm going to bed. Good night!"),
    ("How are things today?","How are you this week?","How do you feel right now?",
     "How has your day been?"),
    ("I wanted to say thanks.","Thank you very much indeed.","You've been a big help. Thanks!",
     "Thanks for helping out."),
    ("Could you and I be friends?","Do you fancy being my friend?","I'd love to be friends.",
     "Can I become your friend?"),
    ("Is there a food you really like?","What sort of food is your favourite?",
     "What's your favourite thing to eat?","Do you ever eat?"),
    ("I could eat right now.","I'm a bit hungry.","I've got an empty stomach.","I need something to eat."),
    ("I just finished a picture.","I tried drawing today.","I have drawn something.",
     "I did some drawing this afternoon."),
    ("Today I played games.","I got to play a game.","I was playing games this morning.",
     "I had a go at a game."),
    ("I finished a short story.","Today I wrote a story.","I came up with a story.",
     "I've just written my own story."),
    ("Today I sang a song.","I tried to sing.","I spent some time singing.","I have sung a song."),
    ("I'm happy right now.","I'm in a good mood.","I feel particularly happy.","I'm very happy today."),
    ("I'm sad at the moment.","I've felt sad all day.","I feel a bit down.","I'm not feeling very happy."),
    ("I'm bored right now.","I can't find anything to do.","I'm getting bored.","I'm so bored today."),
    ("What do you have fun doing?","How do you spend your free time?","What games do you like playing?",
     "What is your idea of fun?"),
    ("What jobs can you do?","What can you do for me?","What is something you do well?",
     "What are you capable of?"),
    ("How do you like the rain?","It has started to rain here.","Rain is falling outside.",
     "I love the sound when it rains."),
)


def reserve(d,p,c,seed):
    used = set()
    for k in ("F","B","L"):
        panel(d,p,c,seed,k,used)
    for k in ("F","B"):
        panel(d,p,c,seed,k,used,LAST)
    assert len(used)==15*SETS
    return used


def cases(d,p,c,seed,with_extra=False):
    used = reserve(d,p,c,seed)
    rows = {k:panel(d,p,c,seed,k,used,SALT,FRESH) for k in ("F","B","L")}
    items = everyday(SMALL)
    assert len(used)==24*SETS
    h = fingerprint([rows,items])
    if not with_extra:
        return rows,items,h
    x = panel(d,p,c,seed,"F",used,SALT+1,FRESH)
    assert len(used)==27*SETS
    return x,fingerprint([x,ORDER])


def validate(d,p):
    extra = {text_id(q) for a,rows in training() for q in rows}
    known = fixed_lines(d,expand_all())|extra
    old = fixed_lines(d,HELD)|{text_id(q) for row in SOCIAL_HELD for q in row}
    new = fixed_lines(d,FRESH)|{text_id(q) for row in SMALL for q in row}
    assert not new&(known|old),sorted(new&(known|old))
    print("Distinct expanded forms",len(known),len(old),len(new))
    assert all(ORDER!=tuple(x) for x in ORDERS)
    assert {x for x in ORDER}==set(range(12)) and ORDER.index(7)<ORDER.index(2) and ORDER.index(9)<ORDER.index(8)
    check(d,p,FRESH,SMALL,expand_all(),extra)
    c = Spoken(d)
    for seed in (1,2,3):
        rows,more,stamp = cases(d,p,c,seed)
        assert all(len(words(q))<=Q and len(words(a))<A for q,a in more)
        x,h = cases(d,p,c,seed,True)
        assert all(tuple(r["script"][k][0] for k in ORDER)==tuple(CODES[j] for j in ORDER) for r in x)
        print("Practice contrast, withheld and new order",seed,stamp,h)


if __name__=="__main__":
    validate(load_json(WORK/"practice.json"),load_json(WORK/"panels.json"))
