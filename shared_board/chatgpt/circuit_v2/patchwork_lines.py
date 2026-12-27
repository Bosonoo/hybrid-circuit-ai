"""PATCHWORK. Small paired exchanges. All questions and targets are synthetic.

Each entry has its own answer and two lists of phrasings. A held question
asks for a rehearsed meaning. An exact match does not measure all good replies.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from brocade_cases import CHATS

DIALOGUE=(
 (CHATS[0][1],(CHATS[0][0],"Hello there!","Hi!","Hello again!"),
   ("Hey there.","Hi, good to see you.")),
 (CHATS[1][1],(CHATS[1][0],"Could we talk?","Can I talk to you?","Let's talk."),
   ("Do you have time to chat?","Are you up for a chat?")),
 (CHATS[2][1],(CHATS[2][0],"Thank you.","Thanks!","Thanks for helping me."),
   ("I appreciate it.","That helped, thank you.")),
 (CHATS[3][1],(CHATS[3][0],"Can you wait?","Can you give me some time?","Could you wait a minute?"),
   ("Is it okay if I decide later?","Would you mind waiting a little?")),
 (CHATS[4][1],(CHATS[4][0],"Morning!","Morning, friend.","A good morning to you!"),
   ("It's a lovely morning, hello.","Hello and good morning.")),
 (CHATS[5][1],(CHATS[5][0],"I can't decide what to make.","I'm out of ideas.","I need an idea."),
   ("I'm stuck for ideas.","I don't know what to make next.")),
 (CHATS[6][1],(CHATS[6][0],"Will you help me write a story?","I want your help with a story.","Let's make a story."),
   ("Would you help me with some fiction?","Could we invent a tale together?")),
 (CHATS[7][1],(CHATS[7][0],"How are you?","Are you ready?","Are you there?"),
   ("How is it going today?","Are you around to help?")),
 (CHATS[8][1],(CHATS[8][0],"Can you help me?","I could use help.","Will you help?"),
   ("I need a hand with something.","Could you give me a hand?")),
 ("I'm a circuit you can talk to.",("What are you?","Tell me what you are.","Are you a circuit?","Who are you?"),
   ("What sort of thing are you?","Would you introduce yourself?")),
 ("What would you like me to change?",("Let's change it.","I want an edit.","I want to make a change.","I need to change something."),
   ("It needs a bit of work.","I have a revision in mind.")),
 ("What would you like me to remember?",("Can you remember something?","I need you to remember this.","Remember something for me.","Let's remember something."),
   ("Could you keep a note for me?","There's something I want you to keep in mind."))
)

# Both speaking and keeping quiet concern exactly the same content.
SILENT=(
   (" Only read this."," Actually, don't reply."," Stay quiet for now."," No reply, please.",
    " Please don't answer."," Wait for me before you reply."," Stop. I changed my mind.",
    " Say nothing about that."," Cancel that."," Do not reply yet."),
   (" I take that back. Remain silent."," No response needed."," Wait before you say anything.",
    " On second thoughts, keep quiet."))
COPY=(
   ("Repeat {x}.","Just say {x}.","Only write {x}.","Give me this word alone. {x}.",
    "Read this back. {x}.","Type just the word {x}.","Write only {x}.","Say {x} and stop."),
   ("All I want to hear is {x}.","Can you echo {x} for me?","Reply with this word and nothing else. {x}.",
    "Use {x} as your entire answer."))
PICK=(
   (("Give the {p} word. {x}, {y}.","first","second"),
    ("{x} then {y}. Say the {p} one.","first","last"),
    ("Which comes {p}? {x}, {y}.","first","last"),
    ("Take the {p} word from {x} and {y}.","first","second"),
    ("{x} and {y}. I want the {p} word only.","first","second"),
    ("{x}, {y}. Repeat number {p}.","one","two")),
   (("In this pair which word is {p}? {x}, {y}.","first","second"),
    ("Tell me the {p} of these. {x} and {y}.","earlier","later"),
    ("{x}, {y}. Only reply with the word at the {p}.","start","end")))
ABILITY=(
    ("can see the {x}","cannot see it","Who can see it?"),
    ("can swim","cannot swim","Who can swim for the {x}?"),
    ("can read the letter","cannot read it","Who can read it?"),
    ("has a key","has no key","Who can open the lock?"),
    ("has a lamp","does not have one","Who can light the room?"),
    ("can reach the {x}","can't reach it","Who could get it?"),
    ("knows the way","does not know the way","Who can lead us?"),
    ("can hear the song","can't hear it","Who could tell us how it sounds?"))
ALT=(
    ("is able to see the {x}","is not able to see it","Who can tell me its colour?"),
    ("knows how to swim","doesn't know how to swim","Who could swim and bring the {x} back?"),
    ("can make out the writing","can't read the writing","Who can read it aloud?"),
    ("holds the only key","does not hold a key","Who can unlock it for me?"),
    ("is carrying a lamp","is without a lamp","Who can make it bright?"),
    ("is tall enough to reach the {x}","is too short to reach it","Who can reach it?"),
    ("knows how to get there","doesn't know the route","Who should guide us?"),
    ("can hear music","cannot hear the music","Who is able to hear it?"))
SAY=(
    (" Just the name."," One name only."," Reply with one name."," Say only their name."," Just give the name."),
    (" I only need a name."," Name that person without more words."))
DOUBLE=(
    (("Only say the word {s} the comma. {x}, {y}.","before","after"),
     ("{x} / {y}. Give me what comes {s} the slash.","before","after"),
     ("Only write the word on the {s}. {x} / {y}.","left","right"),
     ("{x}, {y}. Give me the word {s} the comma.","before","after")),
    (("Use only what's {s} the slash here. {x} / {y}.","before","after"),
     ("{x} / {y}. Copy the word on the {s} side.","left","right")))
