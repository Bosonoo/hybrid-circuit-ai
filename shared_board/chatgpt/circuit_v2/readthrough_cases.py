"""READTHROUGH. Blind an existing set of short stories. No file contains private screens.

Build sheets with 'prepare ROOT seed first', or 'ends' after both source ends.
'read ROOT seed first j count' prints generated stories only in the local terminal.
'mark ROOT seed first j ...' takes one code per displayed card, preserving scores.
Codes are five binary digits (readable, continuity, cause, finish, development)
then a dash and the primary issue. Unmask only after all sheets have a score.
"""
from pathlib import Path
import json
import hashlib
import secrets
import sys
import re
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worldschool_cases as cases
import worldschool_balance as balance

FIRST=("parent","repeat","many","varied","instruction_following")
LATE=("instruction_following","chat")
FAULTS="ok absent fragments loop unrelated mixed wrong_person wrong_tool wrong_use no_effect contradiction cutoff incomplete abrupt thin".split()
SIZE=10
VER=1


def get(p):
    return json.loads(p.read_bytes())


def stamp(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,allow_nan=False).encode()).hexdigest()


def put(p,v):
    if not p.is_file():
        with p.open("xb")as f:
            f.write(json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode())
    assert get(p)==v


def order():
    deck=cases.earlier()+cases.fresh()
    assert balance.seal(deck)=="837595a3887fb8fbd9513da7116a6b5f21e57f965009adc46bec3a2426efddf9"
    selected=[1,15,30,44]
    assert all(deck[k]["mode"]=="return"for k in selected)
    for mode,index in zip(("unseen","wording","long"),(5,11,17)):
        pair=[j for j,z in enumerate(deck)if z["key"]=="draft"and z["mode"]==mode and z["j"]==index]
        assert len(pair)==2 and {deck[j]["twin"]for j in pair}=={0,1}
        selected+=pair
    return deck,selected


def location(home,seed,bundle):
    assert bundle in ("first","ends") and seed in (1,2,3)
    return home/f"v2readthrough{seed}"/bundle


def load(home,seed,arm,bundle,tok):
    deck,selected=order()
    d=home/(f"v2blueleaf{seed}"if arm in LATE else f"v2worldschool{seed}")/arm
    n=(0 if arm=="parent"else 1000) if bundle=="first" else get(d/"done.json")["step"]
    a,b=[get(d/f"eval{n}_{side}.json")["proof"]for side in ("exam","repeat")]
    assert a==b
    tape=d/f"eval{n}_responses.json"
    assert a["file"]==balance.digest(tape)
    answers=get(tape)
    assert stamp(answers)==a["history"]
    result=[]
    for j in selected:
        request=deck[j]
        which,=[i for i,v in enumerate(request["turns"])if v[0]=="story"]
        intro=request["turns"][0][1]
        goal=request["turns"][which][1]
        stage=answers["items"][str(j//12)]
        row=stage["rows"][j%12]
        seq=stage["trace"][which]["ids"][j%12]
        ended=3 in seq
        if ended:
            end=seq.index(3)
            assert all(z==-1 for z in seq[end+1:])
            seq=seq[:end]
        assert all(x>=8 for x in seq)and stamp(seq)==row["story_hash"]
        visible=tok.decode([x-8 for x in seq])
        # Neither teacher answers nor native case ids go into the reading.
        sheet=dict(account=intro,task=goal,story=visible,closed=ended)
        assert not any(ord(q)<32 and q not in "\n\t"for q in visible)
        result.append(dict(sheet=sheet,arm=arm,step=n,case=j,source=a["file"],
                           writer=a["whole"],output=row["story_hash"],receipt=row["receipt"]))
    return result


def prepare(home,seed,bundle):
    path=location(home,seed,bundle)
    path.mkdir(parents=True,exist_ok=True)
    mapping=path/"lock.json"
    alpha=home/"v2books/edition1/alphabet.json"
    assert balance.digest(alpha)==balance.ALPHABET
    tok=Tokenizer.from_file(str(alpha))
    pool=[r for arm in (FIRST if bundle=="first"else LATE) for r in load(home,seed,arm,bundle,tok)]
    if mapping.is_file():
        order=get(mapping)["shuffle"]
    else:
        order=list(range(len(pool)))
        secrets.SystemRandom().shuffle(order)
    assert sorted(order)==list(range(len(pool)))
    visible=[pool[j].pop("sheet") for j in order]
    coded=[pool[j] for j in order]
    put(mapping,dict(version=VER,seed=seed,bundle=bundle,shuffle=order,items=coded,
                     sheet=stamp(visible),script=balance.digest(Path(__file__))))
    put(path/"sheet.json",visible)
    print("locked",seed,bundle,len(visible),stamp(visible),flush=True)


def valid(code):
    return bool(re.fullmatch("[01]{5}-[a-z_]{2,20}",code)and code.split("-")[1]in FAULTS)


def complete(path):
    sheet=get(path/"sheet.json")
    lock=get(path/"lock.json")
    assert stamp(sheet)==lock["sheet"] and len(sheet)==len(lock["items"])
    scores=[]
    for j in range(len(sheet)):
        grade=get(path/f"mark{j}.json")
        assert grade["j"]==j and grade["card"]==stamp(sheet[j]) and valid(grade["mark"])
        scores.append(grade["mark"])
    put(path/"review.json",dict(rubric=VER,cards=stamp(sheet),checks=stamp(scores),count=len(scores)))
    print("completed",len(scores),stamp(scores))


def main(home,operation,seed,bundle,args):
    assert home.is_dir() and not any((v/".git").exists()for v in (home,*home.parents))
    path=location(home,seed,bundle)
    if operation=="prepare":return prepare(home,seed,bundle)
    if operation=="complete":return complete(path)
    sheet=get(path/"sheet.json")
    j=int(args[0])
    assert 0<=j<len(sheet)
    if operation=="read":
        n=int(args[1])
        assert 0<n<=12 and j+n<=len(sheet)
        for k in range(j,j+n):
            print(k,json.dumps(sheet[k],ensure_ascii=True))
    elif operation=="mark":
        assert all(valid(code)for code in args[1:])
        for k,code in enumerate(args[1:],j):
            put(path/f"mark{k}.json",dict(j=k,mark=code,card=stamp(sheet[k])))
        print("marked",j,len(args)-1)
    else:raise ValueError("operation")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["fixture"]:print(order()[1])
    else:main(Path(sys.argv[2]).resolve(),sys.argv[1],int(sys.argv[3]),sys.argv[4],sys.argv[5:])
