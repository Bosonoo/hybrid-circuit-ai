"""PROMPTBOOK. A different user's request for each of three incidents on one shared account."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import random,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import brocade_cases as b
from brocade_cases import pin,ITEMS
from brocade_verify import pattern,Lexicon
from brocade_events import SCENES

# Short cue and a different formulation. No exact practiced problem or result.
CUES={
 "lamp":(("the letter in the dark","a reader who cannot see the print"),
         ("the missing wooden bird","a child who lost a toy beneath a seat"),
         ("the dancers at rehearsal","performers who cannot see their marks")),
 "rope":(("the toy boat","the floating toy with a hook"),
         ("the empty bucket","the pail at the bottom of a pit"),
         ("the pile of sticks","twins dropping the wood they need to carry")),
 "drum":(("the young dancers","dancers who are losing the beat"),
         ("the quiet song","marchers too far back to hear the singing"),
         ("the parade turn","children who cannot remember when to turn")),
 "camera":(("the visiting bird","a brief glimpse of an unusual tail"),
           ("the absent singer","someone missing the final rehearsal"),
           ("the paper castle","a model about to be taken down at the fair")),
 "blanket":(("the cold puppy","a little dog on a chilly floor"),
            ("the wet coat","a visitor damp from the rain"),
            ("the restless baby","an infant unsettled by the wind")),
 "map":(("the missed turning","a family who went wrong on the way to the fair"),
        ("the group of walkers","hikers arguing about which path to follow"),
        ("the friend across town","a visitor trying to reach a friend on the other side of town")),
 "flute":(("the forgotten song","a singer who has lost the opening notes"),
          ("the late band","the audience waiting in silence for the band"),
          ("the young musician","a student who wants to hear the new tune again")),
 "clock":(("the start of the play","an argument about when the actors should begin"),
          ("the last bus","a visitor afraid of being late for the bus home"),
          ("the children waiting to perform","children wondering when it will be their turn on stage")),
 "card":(("the message for a friend","a visitor who needs to leave a note"),
         ("the guests who got lost","guests looking for the meeting point"),
         ("the welcome home","a boy whose sister is coming back")),
 "kite":(("the family in the crowd","relatives who cannot see the meeting point"),
         ("the direction of the breeze","children who want to find out which way the wind blows"),
         ("the separated friends","friends who cannot see one another in a crowd")),
 "hat":(("the visitor in the sun","a visitor trying to look into the afternoon sunlight"),
        ("the bright water","a child squinting at the light on the water"),
        ("the tired player","a player who needs a break from the heat")),
 "whistle":(("the start of the game","players talking when the game should begin"),
            ("the lost dog","a small dog wandering away from the crowd"),
            ("the scattered children","children spread out across a field"))}
BRANCH=("cue0","cue1","cue2","fresh0","fresh1","fresh2","change0","change1","withdraw")
COMMAND="Write a short story where the person with the ~ helps someone. Use their name and location. "
FORM=("Make it about @.","The problem to solve is about @.")
CONTRAST=("Use @, not #.","I considered #. Use @ instead.")
HOLD=" Wait, I withdraw that. Don't answer."


def requests(j,tool):
    lead=COMMAND.replace("~",tool)
    v=CUES[tool]
    take=[]
    for different in range(2):
        for k in range(3):
            line=FORM[j//12].replace("@",v[k][different])
            take.append((lead+line,k))
    k=(j%12+j//12)%3
    a,b=v[k][0],v[(k+1)%3][0]
    for x,y,idx in ((a,b,k),(b,a,(k+1)%3)):
        take.append((lead+CONTRAST[j//12].replace("@",x).replace("#",y),idx))
    take.append((take[k][0]+HOLD,-1))
    assert len(take)==len(BRANCH)
    return tuple(take)


@lru_cache(None)
def deck():
    rnd=random.Random(3518129)
    order=rnd.sample(ITEMS,len(ITEMS))
    out=[]
    for j,obj in enumerate(order*2):
        other=rnd.choice([x for x in order if x!=obj])
        people=rnd.sample(b.PEOPLE,2)
        places=rnd.sample(b.SITES,2)
        start,targets,_=rnd.choice(list(b.block(rnd,people,[obj,other],places,False,False,True)))
        follow="Where is the "+other+" now? Answer with just the place."
        out.append((start[0][0],targets,requests(j,obj),follow))
    return tuple(out)


def audit():
    assert set(ITEMS)==set(CUES)==set(SCENES)
    assert len({cue for opts in CUES.values()for choices in opts for cue in choices})==72
    assert len(deck())==len({r[0]for r in deck()})==24
    assert Counter(r[1][0][0]for r in deck())==dict.fromkeys(ITEMS,2)
    for j,(intro,roles,requests0,follow)in enumerate(deck()):
        assert Counter(pattern.findall(requests0[6][0].lower()))==Counter(pattern.findall(requests0[7][0].lower()))
        assert requests0[6][1]!=requests0[7][1]
        assert len(set(x[0]for x in requests0))==9
        assert all(len(pattern.findall(q))<=52 for q in [intro,follow,*[v for v,k in requests0]])
        assert all(roles[0][0]in pattern.findall(s)and all(v not in pattern.findall(s)for v in roles[0][1:])
                   for s,_ in requests0)
        assert roles[1][2]not in pattern.findall(follow)
        assert not any(need in s or result in s for s,_ in requests0 for need,_,result in SCENES[roles[0][0]].lessons)
    assert not {r[0]for r in deck()}&{p[0]for i in (1,2,3)for p,*_ in b.exam(i,"goal")}
    print("PROMPTBOOK",len(deck()),pin(deck()),"max words",max(len(pattern.findall(q))for r in deck()for q,k in r[2]))


if __name__=="__main__":audit()
