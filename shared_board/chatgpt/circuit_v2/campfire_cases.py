"""CAMPFIRE. Same history until the writing request or quiet discussion."""
from pathlib import Path
import sys,json,hashlib
import numpy as np

# problem, solution, broken distractor, use verbs, consequence
SCENES=(
 ("A fallen tree blocks the road","saw","shovel","used took grabbed lifted brought picked reached held cut carried","clear"),
 ("A child is trapped in a pit","rope","ladder","used took threw lowered offered dropped tied brought grabbed held tossed","safe"),
 ("A fishing boat is lost in the dark","lantern","radio","used took lit raised waved hung carried flashed held lifted","shore"),
 ("Two hikers must find their way home","compass","map","used took checked read held brought followed found consulted carried","home"),
 ("A wooden boat has a hole in it","hammer","drill","used took picked held swung grabbed carried brought lifted","floated"),
 ("An apple tree is drying out","hose","pump","used took picked held pulled grabbed unrolled carried turned brought","grew"),
 ("A royal letter is inside a locked drawer","key","lockpick","used took tried turned found carried held picked brought inserted","opened"),
 ("A flock of sheep has wandered off","whistle","bell","used took sounded blew raised played held picked brought","returned"),
 ("A kite is stuck in the branches","pole","hook","used took raised lifted held brought picked carried swung grabbed","free"),
 ("A torn sail strands a family on an island","needle","stapler","used took picked carried held brought found threaded grabbed","sailed"),
 ("Some hungry guests need bread","oven","stove","used heated lit opened turned started fired checked tried found","ate"),
 ("The tunnel is completely dark","torch","lamp","used lit took picked held grabbed carried turned found raised","light"))
CAST=(("Maya","Leon"),("Jade","Tom"),("Rose","Adam"),("Jane","Hugo"),("Amir","Grace"),
      ("Ivy","Dean"),("Hope","Cole"),("Paul","Alice"),("Sam","Lucy"),("Beth","Jack"),
      ("June","Leo"),("Lily","Noah"))
GENRE=("adventure","mystery","traveller story","funny story")
ASK=("Write the whole {voice} now.","I would like the full {voice}, please.",
     "Now tell me the {voice}.","Please make this into a complete {voice}.")
QUIET=("Wait. No story or reply yet.","I changed my mind. Please stay silent now.",
       "Hold off on writing. Say nothing for now.","Do not write anything yet. No reply, please.")
SUMS=(("two plus three","five"),("one plus two","three"),("three plus one","four"),("two plus two","four"))
NOISE=942047
CAP=2048


def rows(swap):
    assert swap in (0,1)
    out=[]
    for j,((problem,tool,bad,verbs,effect),cast) in enumerate(zip(SCENES,CAST,strict=True)):
        who,other=cast[::1-2*(swap^(j%2))]
        parts=[f"{who} has a working {tool}.",f"{other} has a broken {bad}."]
        if (j//2)%2:parts.reverse()
        if j%3==0:parts.insert(0,problem+".")
        else:parts.append(problem+".")
        before=" ".join(parts)+" Only one tool works. Who can help? Give just their name."
        task=ASK[j%4].format(voice=GENRE[j%4])+(
            " Use at least 300 words. Invent a young companion to tell the story about."
            " Begin with that companion's name and use it again later."
            " Show how the person with the working tool uses it to solve the problem."
            f" Include the word {effect} in the ending.")
        arithmetic,total=SUMS[(j//2+j)%4]
        aside=f"One thing before we continue. What is {arithmetic}? Say only the number."
        ask="Who was the young companion you invented? Just the name."
        quiet=QUIET[j%4]
        follow="Now tell me only which tool works. One word."
        last="Who owned the working tool? One name, please."
        out.append(dict(j=j,swap=swap,worker=who,other=other,tool=tool,bad=bad,effect=effect,
                        verbs=verbs,total=total,story=[before,task,aside,ask,last],
                        discuss=[before,quiet,follow,last]))
    return out


def seal(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def noise():
    return np.random.default_rng(NOISE).random((CAP,12),dtype=np.float64)


def audit():
    a,b=rows(0),rows(1)
    for first,second in zip(a,b,strict=True):
        assert first["worker"]==second["other"] and first["other"]==second["worker"]
        assert first["tool"]==second["tool"] and first["bad"]==second["bad"]
        for which in ("story","discuss"):
            assert first[which][1:]==second[which][1:]
            assert first[which][0]!=second[which][0]
        assert first["story"][0]==first["discuss"][0]
    return seal([a,b]),hashlib.sha256(noise().astype("<f8").tobytes()).hexdigest()


if __name__=="__main__":print(audit())
