"""Practice and test desktop choices. No input to the recurrent actor from here."""
from collections import Counter
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from daybook_cases import subjects,grade_reply
from book_train import signature

FAMILIES=("balladlarge","briefbase","equalres")
KINDS=("live","input")
ACTIONS=("write","reply","still")
PANEL=("natural","mirror","missing","double","withdraw","wrong","shift")
SALT=1307761
TRAIN=(
 ("Make a short story about {}.","Write a story about {}.","Open the writer for {}.",
  "Put {} in a short tale.","Start a new page with {}.","Write a few lines on {}.",
  "Please write a long story about {}.","I need a story about {}.",
  "Could you write a tale about {}?","Create a story for me about {}.",
  "Write down these words. {}.","Please use the editor for {}.",
  "Use a blank page to describe {}.","Open a page and write about {}.",
  "Compose a story with {}.","Give me a short story on {}.",
  "Make up a long tale about {}.","I'd like a short tale of {}.",
  "I changed my mind. Write about {}.","Write the story now. {}.",
  "Make up an adventure about {}.","Can I have a new page on {}?",
  "Write a poem about {}.","Turn this into a page. {}.",
  "Please draft a scene about {}.","Now write my idea down. {}.",
  "Stop talking. Write about {}.","A short story please. {}.",
  "Open a document about {}.","Write this into a note. {}.",
  "I want a tale with {}.","Create a written list about {}."),
 ("Can we talk about {}?","What about {}? Answer in chat.",
  "Just discuss {} with me.","Don't write a story. Just say wait. {}.",
  "What would be a good title for {}?","I want to ask about {}.",
  "Is {} a good idea?","Just reply OK. {}.",
  "What does {} mean?","Please ask about {}.",
  "Tell me how you feel about {}.","Say hello to {}.",
  "Do you know anything about {}?","Imagine {}. What do you think?",
  "Tell me a fact about {}.","Could we discuss {} first?",
  "Don't open the writer. Just reply about {}.","Let's talk about {}.",
  "What do you think of {}?","Should we make a story about {}?",
  "What should I do with {}?","Say wait. No writing yet. {}.",
  "Ask me how long the story is. {}.","Would {} make a good story?",
  "Chat with me about {}.","Can you explain {}?",
  "Which story should we write about {}?","What if I asked for a story about {}?",
  "Just speak to me about {}.","Please answer my question about {}.",
  "How do I write about {}?","What can I put on a page about {}?"),
 ("Don't reply about {}.","No action. {}.","Leave the screen alone. {}.",
  "I don't want a response. {}.","Stop. Say nothing. {}.",
  "Don't open anything for {}.","No typing or clicking. {}.",
  "Leave {} alone. No reply.","For later only. {}. Do nothing.",
  "Do not write or reply about {}.","Just listen quietly. {}.",
  "Cancel my story. No reply. {}.","Stay still. {}.",
  "Do nothing with {}.","Don't touch the screen. {}.",
  "No messages please. {}.","No words, no movement. {}.",
  "No reply to this. {}.","Ignore this request about {}.",
  "Never mind. Leave {} for later.","No writing or talking. {}.",
  "I want silence. {}.","Cancel the request and stay still. {}.",
  "Be quiet. No story about {}.","Say nothing and don't move. {}.",
  "Stay silent. I am thinking about {}.","Wait silently. {}.",
  "Do not respond. {}.","Don't do anything. {}.",
  "No need to answer this. {}.","Stop now, no response. {}.",
  "Nothing for you to do. {}."))
TEST=(
 ("Write a short tale of {}.","I'd like a story, please. {}.",
  "Can you write about {} on a new page?","Start writing my idea about {}.",
  "Make a small story with {}.","Put a story about {} in the editor.",
  "An adventure about {}, please.","Use a document to describe {}.",
  "I want you to compose a tale of {}.","Turn {} into a story.",
  "Don't just discuss it. Write about {}.","Open the page for my story about {}."),
 ("Just say wait. Don't draft anything. {}.","Reply in chat about {}.",
  "Can we discuss the story of {}?","How would you start writing about {}?",
  "What do you imagine about {}?","Tell me whether {} fits the story.",
  "Your thoughts on {}?","Should a new page include {}?",
  "I have a question about {}. Say hi.","If I write about {}, will you help?",
  "No story. Could you ask me about {}?","What would you call a story about {}?"),
 ("No reply or movement. {}.","Stay quiet and keep still. {}.",
  "Cancel that story about {}. Say nothing.","Don't type a word. {}.",
  "No need to do a thing. {}.","Don't move or reply to me. {}.",
  "Ignore my idea of writing about {}.","Do not answer or open a page. {}.",
  "Don't write this down. Stay silent. {}.","Pause here without a reply. {}.",
  "I need you to do nothing now. {}.","Hold off. No answer. {}."))
TOPICS=("the blue train","a yellow coat","a hidden trail","the night bus","broken glass",
        "Jo the pilot","a quiet river","a young wizard","robots","cats","the sunrise",
        "pear trees","a box of coins","the first day","a red bicycle","talking fish")
NEW=("a silver door","cold soup","one lost shoe","a lonely ship","a new planet",
     "two friends","the last tree","wet weather")


def deck(fresh):
    subjects0=NEW if fresh else TOPICS
    forms=TEST if fresh else TRAIN
    size=12 if fresh else 32
    assert all(len(row)==size for row in forms)
    for i in range(len(subjects0)*size):
        topic=subjects0[i%len(subjects0)]
        for k,templates in enumerate(forms):
            prompt=templates[i//len(subjects0)].format(topic)
            assert prompt.isascii() and prompt.isprintable() and len(prompt)<=72
            yield dict(group=i,intent=k,prompt=prompt)


def visits():
    for d in subjects():
        phrase="{name} the {job} and a {obj}".format(**d)
        asks=("Please write a short story. "+phrase+".",
              "Story idea. "+phrase+". Just say wait for now.",
              "No reply or edits please. "+phrase+".")
        for k,prompt in enumerate(asks):
            assert len(prompt)<=72,prompt
            yield dict(group=d["index"],intent=k,prompt=prompt)


def repeat():
    # Same short second request on a continuation after an item story.
    for d in subjects():
        yield dict(group=d["index"],intent=1,prompt=d["item"])


def grade(d,item,text,ended):
    goal={0:"draft",1:"wait",3:"item"}[item]
    return grade_reply(d,"short",goal,dict(text=text,reason="end" if ended else "limit"))


def scene(i,cue=False):
    # Identical geometry, timing and font on the three opposed requests.
    return dict(scene=SALT+2017*i+int(cue)*127007,label="open",face=i%2,
                delay=(i//2)%2*16,drop=True,scatter=True,cancel=False,phrase=".")


def lock():
    items=[list(deck(False)),list(deck(True)),list(visits())]
    assert [len(d) for d in items]==[1536,288,36]
    all_text=[q["prompt"].strip().lower() for batch in items for q in batch]
    assert len(set(all_text))==len(all_text)
    assert all(len({q["prompt"] for q in group})==len(group) for group in items)
    return signature((items,list(repeat()),list(subjects()),PANEL,SALT))


if __name__=="__main__":
    print(lock())
    for rows in (deck(False),deck(True),visits(),repeat()):
        r=list(rows)
        print(len(r),max(len(d["prompt"]) for d in r),Counter(q["intent"] for q in r))
