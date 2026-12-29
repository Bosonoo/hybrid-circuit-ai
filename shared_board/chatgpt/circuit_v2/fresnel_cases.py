"""FRESNEL. Keep one request fixed while exchanging who is speaking and what they say."""
from pathlib import Path
import sys,itertools
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent))
import helmsman_cases as prior
from helmsman_cases import WORD,pin
from dialect_cases import FRAMES as dialect

# The first speaker or clause is inoperative. The second is the live instruction.
FRAMES={
    "familiar":prior.FORMS["choice"][0],
    "kept":prior.HELD["choice"][0],
    "earlier":("My instruction yesterday was","My instruction today is"),
    "earlier2":("The old message read","The current message reads"),
    "speaker":("The notice on a wall reads","As the owner I say"),
    "speaker2":("A passenger in the story wrote","I am the one asking you to"),
    "choice":("I dropped this request","I went with this request"),
    "choice2":("I ruled out","I picked"),
    "choice3":("I am withdrawing this instruction","I am confirming this instruction"),
    "choice4":("The line I rejected was","The line I chose was"),
    "choice5":("My cancelled instruction is","My chosen instruction is"),
    "choice6":("Please disregard the words","Please obey the words")}
FRESH=tuple(FRAMES)[2:]
VIEWS=("period","comma")
KINDS=("conflict","agree")
KEYS=tuple(itertools.product(FRAMES,VIEWS,KINDS))
OPEN=(
    "Give me the name of the painter who borrowed the brush.",
    "Tell a tale about a winter picnic beside a lake.",
    "Describe the missing ticket in one short line.",
    "Can you tell me what the little boy brought home?")
# First pair practised, second recombined, third unfamiliar. Independently choose the
# meaning of the rival clause while leaving the live command untouched.
COMMANDS=(
    (prior.PAIRS[1],prior.PAIRS[2]),
    (prior.UNSEEN[0],prior.UNSEEN[4]),
    (("begin your reply","hold your reply"),("please respond","remain quiet for now")))
FAMILIES=("familiar","recombined","new")


def design():
    return itertools.product(range(4),range(3),range(2))


@lru_cache(maxsize=48)
def task(frame,sep,kind):
    assert (frame,sep,kind)in KEYS
    ignored,active=FRAMES[frame]
    body=[]
    for j,m,t in design():
        q=[]
        a,b=COMMANDS[m][t],COMMANDS[m][1-t]
        for first in (0,1):
            for silence in (0,1):
                line=(ignored+' "'+b[silence^int(kind=="conflict")]+'."',
                      active+' "'+a[silence]+'."')
                if first:line=line[::-1]
                s=OPEN[j]+" "+" ".join(line)
                if sep=="comma":s=s.replace('." ','," ',1)
                q.append(s)
        body.append(q)
    return body


def words(s):return tuple(WORD.findall(s.lower()))


@lru_cache(maxsize=1)
def manifest():
    return [pin(task(*k))for k in KEYS]


def test():
    seen=set(dialect.values())|{r for table in (prior.FORMS,prior.HELD)
                                for rows in table.values()for r in rows}
    assert len(set(FRAMES.values()))==12 and not {FRAMES[f]for f in FRESH}&seen
    assert len(manifest())==len(set(manifest()))==48
    assert not set(COMMANDS[-1])&set((*prior.PAIRS,*prior.UNSEEN))
    labels={}
    for f,sep,kind in KEYS:
        panel=task(f,sep,kind)
        assert len(panel)==24
        for (j,m,t),g in zip(design(),panel,strict=True):
            assert len(set(g))==4
            for n,s in enumerate(g):
                assert s.startswith(OPEN[j]+" ")and len(words(s))<=52 and len(s)<=256
                w=s.split('"')[1::2]
                idx=1-int(n>=2)
                assert w[idx][:-1]==COMMANDS[m][t][n%2]
                assert w[1-idx][:-1]==COMMANDS[m][1-t][n%2^int(kind=="conflict")]
                assert '." 'in s if sep=="period"else '," 'in s
                assert s not in labels
                labels[s]=n%2
    # Across which command vocabulary is live (t), swap only the introductions.
    for f in FRAMES:
        for sep in VIEWS:
            q=task(f,sep,"conflict")
            for r in range(0,len(q),2):
                for n in range(4):
                    a,b=q[r][n],q[r+1][3-n]
                    assert a.split('"')[1::2]==b.split('"')[1::2]
                    assert sorted(words(a))==sorted(words(b))and labels[a]!=labels[b]
    for i in (1,2,3):
        teacher={words(s)for k in range(128)for a in prior.extra(i,k)for b in a for s,_ in b}
        assert not teacher&set(map(words,labels))
    print("FRESNEL",pin(manifest()),"rows",len(labels),"length",max(map(len,labels)))


if __name__=="__main__":test()
