"""GUESTBOOK. Blind deck across all starts. Only possible completions enter."""
from pathlib import Path
import sys,json,random,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guestbook_counts import ARMS,rows,buckets,pin,SETS,PANELS,setup


def select():
    groups=buckets(rows("items","guestbook"),"seed","arm")
    writers=buckets(rows("writers","guestbook"),"seed","arm")
    assert len(groups)==len(writers)==9
    eligible=[]
    for (i,a),tests in groups.items():
        assert pin(tests)==writers[i,a][0]["subjects"]
        assert len(tests)==960
        for z in tests:
            expected=int(z["both"]and not z["violation"]and z["fields"]and z["style"])
            assert z["upper"]==expected and z["auto"]==expected*z["story"]
            if expected:
                assert z["done"]and z["panel"]!="unknown"
                eligible.append(z)
    return writers,eligible


def order(eligible):
    tags=sorted({z["card"]for z in eligible})
    random.Random(2874193).shuffle(tags)
    return tags


def verified(home):
    from recoat_mask import message,Lexicon
    from brocade_counts import content
    writers,eligible=select()
    choices={}
    for i in (1,2,3):
        lex=Lexicon(home,i)
        for a in ARMS:
            d=home/"v2guestbook28"/(a+str(i))
            assert d.resolve()==d
            x=(d/"exam.json").read_bytes()
            y=(d/"repeat.json").read_bytes()
            r,=writers[i,a]
            assert r["repeat"]==hashlib.sha256(y).hexdigest()
            p=json.loads(x)["proof"]
            assert p==json.loads(y)["proof"]and pin(p)==r["exam"]
            assert (p["seed"],p["arm"],p["limit"])==(i,a,128)
            assert p["model"]["active"]==r["active"]and p["tasks"]==r["deck2"]
            for z in eligible:
                if (z["seed"],z["arm"])!=(i,a):continue
                u,v,j=z["dataset"],z["panel"],z["j"]
                trial=setup(u,v,j)
                assert z["target"]==pin(trial)
                block=p["episodes"][u+"_"+v+"_"+str(j-j%12)]
                q=block["calls"][trial["first"]+2]
                text,letters,stop=message(q,j%12,lex)
                roles=trial["roles"]
                assert z["end"]==block["final"]and z["card"]==pin([roles,text])
                assert pin(letters)==z["story_text"]and stop
                flags=content(text,roles,False,(set(),set()),bool(stop))
                assert flags["fields"]and flags["normal_form"]and flags["story"]==z["auto"]
                obj,person,where=roles[0]
                view=dict(facts=[person,obj,where],story=text)
                assert choices.setdefault(z["card"],view)==view
    return [choices[x]for x in order(eligible)]


if __name__=="__main__":
    cards=verified(Path(sys.argv[1]))
    print("Reviewed set",pin(cards),len(cards))
    if len(sys.argv)>2:
        for j in range(int(sys.argv[2]),min(len(cards),int(sys.argv[3]))+1):
            r=cards[j-1]
            print(j,"/".join(r["facts"]),json.dumps(r["story"],ensure_ascii=True))
