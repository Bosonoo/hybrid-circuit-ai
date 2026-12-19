"""Practice short tasks with overlapping language, with and without a screen.

Only the resulting training stream enters a training run. No permission,
operation label or later target is put in an observation.
"""
from collections import Counter
from itertools import chain
from pathlib import Path
from random import Random
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import book_pages as old
from book_pages import journey,book_switch,pad,Frame,BOT
from book_bookmark import encode as key_visits
from books_data import ROOT,Tokenizer,encode_batch as dialogues
import courier_cases as held

SALT=60294259
WRITE=("Please put the exact sentence in {pane}: {s}",
       "In {pane} write the following message: {s}",
       "Put only these words in {pane}: {s}","Copy the text into {pane}: {s}",
       "In {pane} just type: {s}","Save this line in {pane}. {s}",
       "Copy this whole message in {pane}. {s}","Use {pane} for this sentence: {s}",
       "The next line belongs in {pane}: {s}","In {pane}, write this and nothing more: {s}",
       "Please set down this message in {pane}: {s}","Type it exactly in {pane}. {s}",
       "Could you put this in {pane}? {s}","Repeat these exact words to {pane}: {s}")
PAUSE=("Do not type anything now: {s}","Wait before adding this in {pane}. {s}",
       "Leave {pane} alone for now. Wait. {s}","Keep still for now. {s}",
       "I may use this later. Don't write it. {s}","Nothing to type yet. {s}")
QUERY=("Who","What colour","What object")
NOUN=("name","colour","object")
ASK=("Tell me the {q} only in {pane}. {s}","Just the {q} please. Say it in {pane}. {s}",
     "Only the {q} in {pane}: {s}","From this line, tell me the {q} in {pane}. {s}",
     "{query}? Answer in {pane} with one word. {s}",
     "Give just the {q} in {pane}. {s}","Say the {q} in {pane} and nothing else: {s}")
DISCUSS=("In {pane}, suggest a story idea for this. {s}",
         "Just discuss this idea in {pane}. {s}","How about a story? Talk about it in {pane}. {s}")
STORY=("Make a short story in {pane} using this line. Two sentences. {s}",
       "Write two sentences in {pane}, a little tale from this: {s}",
       "A story for {pane}, two sentences please. {s}","In {pane} tell a story about this. {s}")
VERBS=("saw","has","has","has","found","made","wants","carried","had","saved","loves",
       "lost","dropped","took","got","held","chose","gave away","shared","bought")
FROZEN=list(held.cases())
TRIPLES=[frozenset([row["name"].lower(),row["item"],row["colour"]])
         for row in FROZEN+list(old.cases())]
QUOTES={row["line"].lower() for row in FROZEN}
QUESTIONS={row[key].lower() for row in FROZEN for key in held.TASKS}
QUESTIONS.update(row[key].lower() for row in old.cases()
                 for key in ("write","interrupt","shade","who","wait","discuss","other","loaded"))
for group in (old.bookmark_cases,old.margin_cases):
    QUESTIONS.update(row[key].lower() for row in group.cases()
                     for key in ("write","interrupt","colour","copy","note","aside"))
QUESTIONS.update(q.lower() for row in pad.held() for q in row[0])
QUESTIONS.update(q.lower() for q in pad.WAITS)


def excluded(v):
    texts=[text.lower() for _,text in v]
    if hasattr(v,"views"):
        texts.extend(f.light.lower() for part in v.views for f in part if f.light)
    if any(t in QUESTIONS for t in texts):
        return True
    whole=" ".join(texts)
    present=set(re.findall("[a-z]+",whole))
    return any(r<=present for r in TRIPLES) or any(q in whole for q in QUOTES)


def group(r):
    key,tale=old.episode(r)
    n,c,o=(key[k] for k in "nco")
    article="an" if c[0] in "aeiou" else "a"
    line=f"{n} {r.choice(VERBS)} {article} {c} {o}."
    a,b=r.choice(pad.CHAT),r.choice(pad.NOTES)
    initial=r.randrange(4)
    j=r.randrange(3)
    text=dict(s=line,q=NOUN[j],query=QUERY[j])
    copy=r.choice(WRITE)
    drafts=[("chat",0,copy.format(pane=a,**text),line),
            ("note",1,copy.format(pane=b,**text),line),
            ("pause",-1,r.choice(PAUSE).format(pane=b,**text),""),
            ("question",0,r.choice(ASK).format(pane=a,**text),[n,c,o][j]+"."),
            ("talk",0,r.choice(DISCUSS).format(pane=a,**text),r.choice(old.IDEAS).format(**key)),
            ("write",1,r.choice(STORY).format(pane=b,**text),tale)]
    for tag,dest,prompt,reply in drafts:
        frames=[Frame(BOT,initial,"")] if dest<0 else journey(initial,["",""],dest,False,r.random()<.1)
        yield tag,pad.Visit([("user",prompt),("assistant",reply)],[frames])


def samples(label,counts):
    if label!="dispatch":
        raise ValueError(label)
    r=Random(SALT)
    oldtext=old.samples("pages",Counter())
    dialogue=book_switch.examples("switch",Counter())
    reject=book_switch.exclusions()
    while True:
        group_rows=list(group(r))
        if any(excluded(v) or reject(v) or len(v[0][1])>95 or len(v[1][1])>128 for _,v in group_rows):
            counts["removed_groups"]+=1
            continue
        for key,src,n in (("ordinary",dialogue,6),("page",oldtext,8)):
            for _ in range(n):
                v=next(src)
                while excluded(v):
                    counts["removed_"+key]+=1
                    v=next(src)
                group_rows.append((key,v))
        r.shuffle(group_rows)
        for k,v in group_rows:
            counts["visits_"+k]+=1
            v=pad.Visit(v,v.views) if hasattr(v,"views") else Plain(v)
            v.stat=(counts,k)
            yield v


class Plain(list):
    pass


def encode(codec,visits):
    optical=[v for v in visits if hasattr(v,"views")]
    plain=[v for v in visits if not hasattr(v,"views")]
    eyes=iter(key_visits(codec,optical))
    words=iter(dialogues(codec,plain))
    for v in visits:
        row=next(eyes if hasattr(v,"views") else words)
        totals,k=v.stat
        totals["contacts_"+k]+=len(row)
        totals["targets_"+k]+=sum(int(bool(z&32768)) for z in row)
        yield row


if __name__=="__main__":
    from book_mix import make
    print(held.stamp(),flush=True)
    make("dispatch",3,Tokenizer.from_file(str(ROOT/"alphabet.json")),8000000,sampler=samples,encoder=encode)
