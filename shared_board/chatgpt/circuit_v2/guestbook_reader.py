"""GUESTBOOK. Render masked cards with a key to identical passages. No scoring here."""
import json,re,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guestbook_mask import pin,verified


def render(cards):
    # Preserve all words and exact character case. No generalisation of verbs,
    # scene, action, object, punctuation, spacing, invented words or typos.
    table={}
    key=[]
    for j,r in enumerate(cards,1):
        name,tool,site=r["facts"]
        raw=r["story"]
        assert "@" not in raw and "#" not in raw
        assert re.fullmatch(r"[a-zA-Z]+",name) and re.fullmatch(r"[a-zA-Z]+",site)
        view=raw
        if name.lower()!=site.lower() and site.lower()!=tool.lower() and name.lower()!=tool.lower():
            view=re.sub(r"\b"+re.escape(name)+r"\b","@",raw)
            view=re.sub(r"\b"+re.escape(site)+r"\b","#",view)
        assert view.replace("@",name).replace("#",site)==raw
        token=tool,view
        index=table.setdefault(token,len(table)+1)
        key.append((j,index,name,site))
    return list(table),key


def restore(words,key):
    cards=[]
    for pos,(j,index,name,site)in enumerate(key,1):
        assert pos==j
        tool,view=words[index-1]
        cards.append(dict(facts=[name,tool,site],story=view.replace("@",name).replace("#",site)))
    return cards


if __name__=="__main__":
    data=verified(Path(sys.argv[1]))
    words,key=render(data)
    assert restore(words,key)==data
    print(json.dumps(dict(fingerprint=pin(data),display=pin([words,key]),n=len(data),unique=len(words))))
    which=sys.argv[2] if len(sys.argv)>2 else "all"
    if which=="all":print(json.dumps([words,key],ensure_ascii=True,separators=(",",":")))
    elif which=="data":
        block=words if sys.argv[3]=="words" else key
        for r in block[int(sys.argv[4]):int(sys.argv[5])]:print(json.dumps(r,ensure_ascii=True))
    else:assert which=="check"
