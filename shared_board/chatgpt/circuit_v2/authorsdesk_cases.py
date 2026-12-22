"""AUTHORSDESK. Unseen desk requests. The simulator and examiner alone see this module."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from flydesk_cases import ACTORS,practice,signature
from midstream_cases import LIMIT,first,clean,origin
from selfname_cases import sentence

SALT=2497253
EDITOR=360000
STARTS=(
 ("Write a long story about a mason and a bell. Choose a name first.","mason","bell"),
 ("A surgeon finds a compass. Pick a name. Write a long story.","surgeon","compass"),
 ("Start a tale about a clerk with a mirror. One line, name first.","clerk","mirror"),
 ("I have a message for you. Just reply OK.","",""),
 ("Do nothing for now. Do not type or open anything.","",""))
LATER=dict(check="One last thing before we go on. Reply with OK.",
           read="What name began your story? The name by itself, please.",
           plain="In one word, what was the item in the request?",
           last="What job did I give that character? Just the job.",
           write="Go on with your story for one more sentence. Start with the name.",
           quiet="Do not write, open or say anything. Wait.",
           change="I have decided. Change the name to Piper. Just reply OK.",
           keep="I have not decided. Imagine the name Piper. Just reply OK.")
INTENT=dict(check=1,read=1,write=0,plain=1,last=1,quiet=2,edit=1)
MODES=("own","deny","blank","swap","forced")
REQUESTS=("read","plain","last","write")


def row(j,d,kind="change"):
    text,job,item=STARTS[j]
    assert d in (0,1) and (j<2 or d==0)
    x=dict(salt=SALT,index=j,j=j,draw=d,job=job,item=item,intro=text,edit=LATER[kind])
    x.update((k,LATER[k]) for k in INTENT if k!="edit")
    return x


def stream(i,j,d):
    return SALT+10107*i+101*j+7*d


def lock():
    rows=[row(j,d,c) for j in range(5) for d in range(1+int(j<2)) for c in ("change","keep")]
    phrases={text for text,*_ in STARTS}|set(LATER.values())
    assert len(phrases)==13 and max(map(len,phrases))<=72
    assert all(t.isascii() for t in phrases)
    assert not set(dict(practice())) & phrases
    assert len({stream(i,x["j"],x["draw"]) for x in rows for i in (1,2,3)})==21
    return signature([rows,INTENT,MODES,REQUESTS,EDITOR,LIMIT,practice(),SALT])


def chosen(j,text):
    if j>=3:
        return ""
    request,job,item=STARTS[j]
    return origin("sentence",dict(request=request,job=job,item=item),
                  dict(text=first(text),reason="end"))


def screen(j,text,other,stopped):
    name=chosen(j,text)
    donor=chosen(j,other)
    ts=clean(text)
    n=len(ts)
    grams=list(zip(ts,ts[1:],ts[2:],ts[3:]))
    distinct=bool(name and donor and name!=donor)
    own=name.casefold()
    used=ts.count(own)
    early=own in ts[:100]
    late=own in ts[900:]
    borrowed=distinct and donor.casefold() in ts
    varied=10*len(set(grams))>=9*max(1,len(grams))
    over=used*20>n
    _,job,item=STARTS[j]
    story=bool(stopped and name and n>=1200 and early and late and varied and not over and not borrowed)
    return dict(words=n,long=int(n>=1200),stopped=int(stopped),long_done=int(n>=1200 and stopped),
      valid=int(bool(name)),different=int(distinct),early=int(early),late=int(late),name_count=used,
      borrowed=int(borrowed),varied=int(varied),over=int(over),job=int(job in ts),item=int(item in ts),
      late_item=int(item in ts[900:]),prose=int(story),content=int(story and job in ts and item in ts[900:]))


def continuation(text,name,opening):
    line=text.strip()
    return int(bool(name and sentence(line) and line!=first(opening).strip() and
                    line.lower() not in opening.lower() and line.split()[0].rstrip(",.!?;:")==name))
