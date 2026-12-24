"""FIRSTTELL. Same practice answers and settings in both directions. No trial strings saved."""
from pathlib import Path
from collections import Counter
import hashlib,random,sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foreshadow_cases as tasks
from incharacter_cases import JOBS,DEVICES

SEED=928652
N=32
DIRECTIONS=("forward","reverse")
BOOK=("forward","reverse","once","gru")
TYPE=dict(forward="twice",reverse="twice",once="once",gru="gru")


def label(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()


def practice(tok,columns,i):
    assert i in (1,2,3)
    r=random.Random(SEED+i)
    ok=set(columns)
    def pieces(s):return [z+8 for z in tok.encode(s).ids]
    frames=[]
    for a in tasks.ASKS:
        for b in tasks.ASKS:
            story,job=a[0],b[1]
            if len(pieces(" "+story))-len(pieces(story))==len(pieces(" "+job))-len(pieces(job)):
                frames.append((story,job))
    assert frames
    for step in range(N):
        pairs=[]
        notes=Counter()
        while len(pairs)<8:
            notes["draws"]+=1
            assert notes["draws"]<=500
            k=len(pairs)
            episodes=tasks.worlds(r)
            choice=r.randrange(4)
            ids=(choice,choice^(2 if k%2 else 1))
            who=r.choice(tasks.original.NAMES)
            story,job=r.choice(frames)
            middle=(r.choice(tasks.original.CHATS[:4])if (step+k)%2 else tasks.aside(r))
            linked=[]
            for j in ids:
                q=episodes[j]
                assert q["j"]//3!=q["d"]//3
                s=tasks.tale(r,q,who)
                role=(q["job"],q["tool"],q["effect"])
                replies=(q["job"],s)
                item=[]
                for turn in (0,1):
                    starts=q["setup"]+" "+(job,story)[turn]
                    end=(story,job)[turn]
                    row=[(starts,replies[turn],role,1-turn),(*middle,None,-1),
                          (end,replies[1-turn],role,turn)]
                    item.append(row)
                assert Counter(" ".join(v[0]for v in item[0]).split())==Counter(" ".join(v[0]for v in item[1]).split())
                assert sorted(v[1]for v in item[0])==sorted(v[1]for v in item[1])
                size=lambda row:sum(4+len(pieces(v[0]))+len(pieces(v[1])) for v in row)+1
                if size(item[0])!=size(item[1]):notes["boundary"]+=1;break
                if not all(set(pieces(v[1]))<=ok for v in item[0]):notes["columns"]+=1;break
                if any(len(pieces(v[1]))>=192 for v in item[0]):notes["limit"]+=1;break
                linked.append(item)
            if len(linked)==2:
                assert linked[0][0][0][2][0]!=linked[1][0][0][2][0]
                pairs.append(linked)
        r.shuffle(pairs)
        orders=[[[[q,a,t,y]for q,a,t,y in v[turn]]for pair in pairs for v in pair]for turn in (0,1)]
        metrics=dict(batch=step,paired=label(orders),attempts=notes["draws"],boundary=notes["boundary"],
           columns=notes["columns"],rejected=notes["limit"],frames=len(frames))
        assert metrics["attempts"]==8+sum(metrics[k]for k in ("boundary","columns","rejected"))
        yield orders,metrics


def audit(h,i):
    from tokenizers import Tokenizer
    path=h/"v2books/edition1/alphabet.json"
    a=json.loads((h/f"v2whetstonecpu{i}"/"collect.json").read_bytes())["proof"]
    tok=Tokenizer.from_file(str(path))
    counts=Counter()
    for orders,meta in practice(tok,a["columns"],i):
        for k in ("attempts","columns","rejected","boundary"):counts[k]+=meta[k]
        for row in orders[0]:
            assert [x[-1]for x in row]==[1,-1,0]
    print("FIRSTTELL",i,dict(counts))


if __name__=="__main__":
    for idx in (1,2,3):audit(Path(sys.argv[1]),idx)
