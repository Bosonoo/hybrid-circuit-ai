"""One prefix, three requests. The cues are labels only in the ordinary linguistic sense."""
from pathlib import Path
from functools import lru_cache
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import brocade_cases as c
from brocade_events import SCENES
from brocade_verify import pattern,Lexicon
from brocade_cases import pin

PANELS=("quote","hint","retold")
ARMS={"focus":"bobbin","field":"bobbin","mixed":"patchwork"}
CUES={
    "lamp":(
        ("the letter","Someone is trying to make out a note after nightfall."),
        ("the wooden bird","A little toy has gone missing beneath a chair."),
        ("the rehearsal","The performers cannot tell where to stand on the stage.")),
    "rope":(
        ("the toy boat","A model ship is drifting too far from its young captain."),
        ("the bucket","A pail lies at the bottom of a deep hole."),
        ("the sticks","Two kids keep losing pieces of their bundle of firewood.")),
    "drum":(
        ("the dancers","Young people on the dance floor cannot stay in step."),
        ("the marchers","The back of a long procession cannot hear the singers."),
        ("the parade","The kids in the procession need a cue at the corner.")),
    "camera":(
        ("the little bird","A rare feathered visitor is about to fly away."),
        ("the absent singer","The choir is meeting for the last time without one of its members."),
        ("the paper castle","A carefully made model from the fair is about to be taken apart.")),
    "blanket":(
        ("the puppy","A very young dog is shivering on the tiles."),
        ("the wet coat","A guest got soaked coming to the concert."),
        ("the baby","An infant cannot settle because of a chilly breeze.")),
    "map":(
        ("the fair","Parents and children on their way to the carnival took a wrong turn."),
        ("the walkers","The hikers cannot decide which trail to follow to a village."),
        ("the friend in town","A traveller needs directions to a friend's address across the city.")),
    "flute":(
        ("the forgetful singer","A vocalist is stuck on the opening of a familiar song."),
        ("the late band","A concert cannot begin because the musicians have not arrived."),
        ("the young musician","A pupil would like to practise a melody but needs to hear it again.")),
    "clock":(
        ("the play","The cast cannot agree on a time for the opening scene."),
        ("the last bus","A guest is anxious about catching the final ride home."),
        ("the children waiting to perform","A group of young performers has to wait for noon.")),
    "card":(
        ("the message for a friend","A guest needs to leave a few words for someone who is away."),
        ("the missing meeting point","The people arriving do not know which entrance to use."),
        ("the returning sister","A boy is preparing to greet his sister when she gets home.")),
    "kite":(
        ("the meeting point","Two parents in a crowd cannot see where they are supposed to meet."),
        ("the breeze","Some kids want to know which way the air is moving."),
        ("the lost friends","Several companions have become separated among hundreds of people.")),
    "hat":(
        ("the afternoon sun","A spectator cannot follow a game because of the glare."),
        ("the bright water","The light coming off the bay hurts a little one's eyes."),
        ("the tired player","An athlete is getting too hot and needs a break.")),
    "whistle":(
        ("the talking players","Two teams are chatting instead of getting ready to begin."),
        ("the missing dog","A small pet has strayed from its owner among noisy people."),
        ("the spread out children","The kids are far apart on the grass and have news to hear.")),
}
assert list(CUES)==list(SCENES)


def cue(item,k,kind):
    if kind=="quote":return "Here is the problem. "+SCENES[item].lessons[k][0]
    hint,retold=CUES[item][k]
    if kind=="hint":return "Make it about "+hint+"."
    assert kind=="retold"
    return "Here is the problem. "+retold


@lru_cache(maxsize=3)
def deck(i):
    result=[]
    for j,(prefix,request,roles,other,_)in enumerate(c.exam(i,"familiar")):
        item=roles[0][0]
        assert len(prefix)==1 and sum(v[0]==item for v in roles)==1
        stem=request[c.TALE]
        forms={p:[stem+" "+cue(item,n,p) for n in range(3)]for p in PANELS}
        cancel=forms["hint"][j//4%3]+" Wait. I changed my mind. Do not reply."
        result.append((prefix[0],roles,stem,forms,cancel,other))
    return result


def audit(home=None):
    for i in (1,2,3):
        lex=Lexicon(home,i)if home else None
        group=deck(i)
        assert len(group)==48
        for j,(start,roles,stem,forms,stop,ask) in enumerate(group):
            assert set(forms)==set(PANELS)and all(len(set(v))==3 for v in forms.values())
            assert len({q for v in forms.values()for q in v})==9
            assert (stem,forms,stop,ask)==group[j-j%4][2:]
            for line in (start,stem,stop,ask,*sum(forms.values(),[])):
                assert len(pattern.findall(line))<=52 and line.isascii()and len(line)<=550
                if lex:assert len(lex.ids(line))<=224
            for p,lines in forms.items():
                for k,q in enumerate(lines):
                    item=roles[0][0]
                    assert q.startswith(stem) and pattern.findall(q).count(item)==1
                    assert not any(x[1] in pattern.findall(q)for x in roles)
                    assert all(v[2]not in q for v in SCENES[item].lessons)
                    assert all(v[1].replace("~",item)not in q for v in SCENES[item].lessons)
        print(i,pin(group),len(group)*9,"requests")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    audit(Path(sys.argv[1])if len(sys.argv)>1 else None)
