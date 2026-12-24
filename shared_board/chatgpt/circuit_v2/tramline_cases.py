"""TRAMLINE. Same hidden operation as GROVER. Plain dialogue over actual stop codes."""
import sys,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import grover_cases as c

LETTERS="ABCDEFGHIJKLMNOPQRSTUVW"
DECK="ecda3e2ea79fab267cb76b156d87d25a0641dc0f1c0f7b7cdee6df1d934c9db0"
QUESTIONS=("From {} on {}?","Where from {} by {}?","Take {1} from {0}. Which stop?",
           "Which stop from {} via {}?")
ARMS=("decay","plain","shuffled")
SAVES=(100,1000,4000,8000,12000,16000,24000,32000)
SAMPLES=25


def seats():
    assert c.seal(c.deck())==DECK
    return c.deck()


def labels(arm):
    assert arm in ARMS
    return c.labels("shuffled"if arm=="shuffled"else "rc")


def pack(ids,panel,form=0):
    # The examiner alone knows which stop is correct.
    assert panel in (0,1,2)and 0<=form<len(QUESTIONS)
    out=[]
    for place,command,_ in seats()[panel]:
        s=QUESTIONS[form].format(LETTERS[place],LETTERS[command].lower())
        out.append((0,1,*ids(s),3,2))
    assert len(out)==len(set(out))
    # Some space-prefixed services need one extra piece. Pad at the
    # left with the existing reset symbol, never inside the conversation.
    width=max(map(len,out))
    assert min(map(len,out))==width-1
    return [(0,)*(width-len(q))+q for q in out]


def stations(ids):
    bank=[ids(k)for k in LETTERS]
    assert all(len(z)==1 for z in bank)and len(set(bank))==23
    return [z[0]for z in bank]


def directory(home,seed,arm):
    assert seed in (1,2,3)and arm in ARMS
    return home/f"v2tramline{seed}"/arm


def code(r):
    assert len(r)>0 and all(k in "abcdefghijklmnopqrstuvwxyz"for k in r)
    return ".".join(r[j:j+16]for j in range(0,len(r),16))


if __name__=="__main__":
    import worldschool_balance as b
    assert sys.flags.isolated and not sys.flags.optimize
    ids=b.encoder(Path(sys.argv[1]))
    print("alphabet",c.seal(stations(ids)))
    for k in range(4):
        q=sum((pack(ids,i,k)for i in (0,1,2)),[])
        print("questions",k,len(q),len(q[0]),c.seal(q))
