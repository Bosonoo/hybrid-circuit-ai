"""Offline length curriculum. No generator or plot skeleton in the learner.

Long historical chapters are different from complete original stories. A
second source uses a common object to relate three or four short public
stories. The linking prose is written here and is subject to the same
overlap check as all other training text. Never rate a collection of pasted
pieces as an original story.
"""
import re
from collections import Counter,defaultdict
from pathlib import Path
from random import Random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from book_salon import (accept,load,reserved,ROOT,Tokenizer,make,signature,turns,article,
                        interleave,suitable,WEAK,LOC)
from book_weave import longbook
from book_chronicle import fresh
from book_grounded import new,MAKERS
from book_mix import simple
from book_work import COATS

SALT=55012319
COMMON=set(("hat map lamp kite apple bird clock door tree cup bag letter glove cookie stone coat mirror box key "
            "ship book dress train ball game pencil bicycle jewel bike scarf coin bottle feather flower cake drum "
            "camera basket shoe potato chair bell cloud balloon button ring boat toy blanket star leaf seed shell "
            "wheel plate bear gift plant robot spoon violin brush flute hammer song ticket stick jar plane stone "
            "sword puppet shop rock present cart bench bridge piano crown mask cake crown garden castle").split())
ROLES=MAKERS+"sailor miller baker nurse librarian skater chef pilot apprentice driver singer woodsman weaver clown".split()
PLACES=LOC+"inn market shed docks festival station harbour school castle studio town shop".split()


def grouping(r):
    allowed=accept()
    waiting=defaultdict(list)
    # The witnesses have a shared word. Evidence for that link is in each
    # story itself. Never cut a passage at an arbitrary word.
    for story in simple():
        if not 1200<len(story)<3800 or not suitable(story) or WEAK.search(story):
            continue
        words=story.split()
        if not 248<=len(words)<=540 or not story.rstrip("\"'”’").endswith((".","?","!")):
            continue
        if not allowed([("assistant",story)]):
            continue
        freq=Counter(re.findall(r"[a-z]+",story.lower()))
        common=sorted(w for w in COMMON if freq[w]>=2)
        if not common:
            continue
        topic=r.choice(common)
        group=waiting[topic]
        group.append(story)
        if len(group)>=3 and sum(len(t.split()) for t in group)>=1060:
            r.shuffle(group)
            yield topic,tuple(group)
            waiting[topic]=[]


def thread(r,topic,stories):
    pick=r.choice
    a,b=new(r,2)
    role=pick(ROLES)
    place=pick(PLACES)
    shade=pick(COATS)
    kind=pick(("thread","keepsake","stage"))
    topicword=topic.upper()
    if word_hit(" ".join(stories),a) or word_hit(" ".join(stories),b):
        return
    if kind=="thread":
        premise=f"a lost {shade} box and a {topic}"
        task=pick(["make the last scene solve the problem","let someone work it out",
                   "bring the mystery to an end","give it a surprising ending"])
        opening=pick([f"A letter arrived at the {place} for {a} the {role}. There was no stamp.",
                      f"On the last day of winter, {a} the {role} got a letter at the {place}.",
                      f"One morning {a} found an envelope. It was addressed to the {role} at the {place}."])
        clue=pick([f"The {shade} box had vanished. In its place were some pages and a note from {b}.",
                   f"Inside was a message from {b} about the {shade} box that had gone missing.",
                   f"The writing was so small that {a} needed a glass to read it. It was from {b}, who had lost a {shade} box."])
        note=(f'"Dear {a}, I know how to find it now. Read the stories I sent you. '
              +pick(["Find something they all share.","Look for a word that comes up in every one.",
                     "Think about what they have in common."])
              +' Say that word to the old guard at sunset."')
        head=opening+" "+clue+"\n\n"+note+"\n\n"+pick([
            f"{a} served some tea and read the first page.",
            f"That was a queer errand for {article(role)}. Still, {a} had an hour to spare.",
            f"There was no time to lose. {a} began to read."])
        end=pick([f"At sunset {a} walked back to the {place}. The guard was waiting.",
                  f"The sun was dropping behind the {place} when {a} came upon the guard.",
                  f"{a} could hardly wait to tell the guard. Just as the sun went down, there he was."])
        end+=f'\n\n"{topicword}!" called {a}.\n\n'+pick([
            f'The guard grinned. "Quite right." He reached under his stool and pulled out the missing {shade} box.',
            f'Out came a little {shade} box from under his arm. "So you are the one {b} sent!"',
            f'"It took you long enough!" laughed the guard, handing over the lost box. It was {shade}, just as {b} had said.'])
        end+="\n\n"+pick([f"That night {b} got the box back, and {a} kept the stories.",
                           f"The {role} carried it home. Inside, under a layer of tissue, was a tiny silver {topic}.",
                           f"{a} had imagined a box full of gold. Instead there was a folded note. It said, 'Your turn to hide it.'"])
    elif kind=="keepsake":
        premise=f"a {shade} {topic} that nobody could remember"
        task=pick(["show why it mattered","give it a warm ending","bring back the first idea at the end"])
        head=pick([f"{a} was the only {role} at the {place} who could mend a memory.",
                   f"Everyone at the {place} knew {a} could fix things. After all, {a} was {article(role)}.",
                   f"{a} the {role} was packing up for the night at the {place}."])
        head+=f' A stranger named {b} had come to ask for help.\n\n"I used to dream of a {shade} {topic}," said {b}. '
        head+=pick(['"It meant something. Can you help me remember what it was?"',
                    '"Why did I love it so much? I can remember the colour and nothing else."',
                    '"I can picture it now. But where did it come from?"'])
        head+=f'\n\n{a} had an idea. "I keep a book of all the tales people tell me. Shall we try a few?"'
        head+=f"\n\n{b} nodded. In the book, under the word {topicword}, the first story began."
        end=f'"Now I remember!" said {b}. "My father used to tell me these stories. '
        end+=pick([f'He drew a little {shade} {topic} in the corner of each page."',
                   f'He made me a {topic} out of paper and painted it {shade}."',
                   f'We had a secret sign. A {shade} {topic} meant it was time for a story."'])
        end+=f"\n\n{a} handed {b} the book. "+pick([
            f"The {role} had seen hundreds of treasures, but never anyone quite so pleased.",
            f"Inside the back cover was a drawing in {shade} ink, still bright after all those years.",
            f"Before leaving the {place}, {b} added one more story. This one was about a very clever {role}."])
    else:
        premise=f"a show about {article(topic)}"
        task=pick(["end with a surprise","make the last scene matter","give it a happy ending"])
        head=pick([f"The stage at the {place} was empty. {a} the {role} had never seen it so quiet.",
                   f"{a} was {article(role)} who had never acted in a play. And yet here was {a}, at the {place}, about to go on stage.",
                   f"The crowd had come to see a show at the {place}. Behind the curtain, {a} the {role} sat in silence."])
        head+=f' The actors were late and the audience was getting restless.\n\n"All we have is this {shade} {topic}," said {b}. '
        head+=f'"What can we do with it?"\n\n"Give it to me," said {a}. "I know a story."'
        head+=f"\n\nThe curtain went up. A {role} stood alone in a pool of light and began to speak."
        end=pick([f"The room was silent. Then {b} began to clap, and so did everyone else.",
                  f"Behind the curtain, the actors were listening too. Nobody had noticed them arrive.",
                  f"When {a} finished, a small voice called out, 'Tell another one!'"])
        end+=f"\n\n{a} took a bow. "+pick([
            f'The actors were ready at last. But all anyone wanted was one more tale about {article(topic)}.',
            f'By the time the lights went down, even the mayor was asking for lessons from the {role}.',
            f'The next morning a new sign appeared at the {place}. It said, "{a} and the {shade.title()} {topic.title()}. Sold out."'])
    return dict(a=a,b=b,role=role,place=place,kind=kind,premise=premise,task=task,head=head,end=end)


def word_hit(t,a):
    return bool(re.search(r"\b"+re.escape(a)+r"\b",t,re.I))


def frame(r,topic,stories,part):
    a,b,role=part["a"],part["b"],part["role"]
    site=part["place"]
    links=r.sample([
        f"The {role} paused. A {topic}. It seemed an odd detail to keep.",
        f"{a} went on to the next tale.",
        f'"There it is again," whispered {b}.',
        f"A little later the clock at the {site} struck four. {a} looked up, then went on.",
        f"{a} stopped for a drink of water before starting again.",
        f"The wind rattled the windows of the {site}. For a moment {a} forgot what came next.",
        f'There was a moment of quiet. Then {a} began again.',
        f"{b} wondered what would come next.",
        f"The next story was quite different.",
        f'"Another one?" said {a}.',
        f"That made {b} smile.",
        f"{a} took a deep breath."],len(stories)-1)
    whole=[part["head"],stories[0]]
    for lead,body in zip(links,stories[1:],strict=True):
        whole.extend((lead,body))
    whole.append(part["end"])
    return "\n\n".join(whole)


def request(r,part):
    a,b,role,site,what,task=[part[k] for k in ("a","b","role","place","premise","task")]
    who=r.choice([f"{article(role)} called {a}",f"{a} the {role}",f"{article(role)} named {a}"])
    family=r.choice([f"{who}, {b} and {what} at the {site}",f"{who} and {what}",f"{who} at the {site}",
                     f"{what} and {who} at the {site}",f"{who} and {what} at the {site}"])
    length=r.choice(["a long story","a long tale","a story of at least 1200 words",
                     "a long story with shorter stories inside it","a full story of 1,200 words or more",
                     "a long story","a long piece of fiction","a long story with an ending"])
    long=r.choice(["Tell me ","Make up ","Can you write ","Write ","I'd like ","Please write "])+length
    start=long+r.choice([" about "," with "," featuring "])+family
    return start+r.choice([". Please "+task+".","."," and "+task+"."]),family


def connected(r):
    for topic,stories in grouping(r):
        t=thread(r,topic,stories)
        if not t:
            continue
        long=frame(r,topic,stories,t)
        if not 1200<=len(long.split())<=2200:
            continue
        q,about=request(r,t)
        if r.random()<.2:
            yield turns("I have an idea for a story about "+about+".",
                        r.choice(["How long should the story be?","Do you want me to write it now?"]),
                        r.choice(["Yes, please. A long one.","Write a long story now.",
                                  "I'd like the whole story, please. At least 1200 words."]),long)
        else:
            yield turns(q,long)
        # Auxiliary short tasks share a topic. No target length, phase or
        # latent answer code appears on an input channel.
        a,b,role,site=[t[k] for k in ("a","b","role","place")]
        if r.random()<.75:
            query=r.choice(["Tell a short story about ","A very short scene about ","Write a tiny tale featuring "])
            if t["kind"]=="thread":
                small=f"{a} the {role} found a message from {b} at the {site}. There was a picture of {article(topic)} on the back. When {a} said the word out loud, a guard appeared and handed over the missing box."
            elif t["kind"]=="stage":
                small=f"The actors were late, so {a} the {role} told a story about {article(topic)}. It made {b} laugh so much that the next night everyone at the {site} came back to hear {a} again."
            else:
                small=f"{b} had forgotten a story about {article(topic)}. At the {site}, {a} the {role} opened an old book and found it. It was a story that {b} had loved as a child."
            yield turns(query+about+".",small)
        if r.random()<.54:
            yield turns("I have a story idea about "+about+". Don't write it yet. Ask something first.",
                        r.choice([f"What should {a} do first?",f"What is {a} worried about?",
                                  f"Who will help {a}?",f"Where does {a} live?"]))


def samples(group,counts):
    if group!="ballads":
        raise ValueError(group)
    r=Random(SALT)
    allow=accept()
    known=set().union(*(reserved(k)[0] for k in ("chat","lessons","fiction")))
    # Weights are per visit, not per word. Let the finite chapter source
    # finish naturally. Unconnected short stories diversify style.
    stream=interleave(r,{"chapter":(16,longbook(r)),"linked":(36,connected(r)),"compact":(48,fresh(r))})
    for tag,s in stream:
        mark=signature(s)
        if mark in known or not allow(s):
            counts["discard"]+=1
            continue
        known.add(mark)
        n=len(s[-1][-1].split())
        counts[tag]+=1
        counts[tag+"_long"]+=n>=1200
        counts[tag+"_words"]+=n
        counts["multiturn"]+=len(s)>2
        yield s


if __name__=="__main__":
    load()
    make("ballads",2,Tokenizer.from_file(str(ROOT/"alphabet.json")),8200000,sampler=samples)
