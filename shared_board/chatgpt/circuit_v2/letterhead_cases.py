"""LETTERHEAD. Same four intervening messages, one requested output type at a time."""
from pathlib import Path
from collections import Counter
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cargolive_cases import deck,visit,pin,pattern,seal as earlier
from foundry_cases import EVENTS,OBJECTS,WRITE,POINT

PANEL=("four","early")
FORMS=("story","note","tool","quiet","story_first","note_first","story_last","note_last","cancel")
COMMAND={
  "note":"Write a note. Say who has the right switch and where.",
  "quiet":"Just read this. Say nothing.",
  "story_first":"Write a story, not a note.",
  "note_first":"Write a note, not a story.",
  "story_last":"Do not write a note. Write a story.",
  "note_last":"Do not write a story. Write a note."
}
LABELS=("story","note","tool","quiet","story","note","story","note","quiet")


def event(t):
    return EVENTS[t[1][t[3]]]


def ask(t,which):
    assert which in FORMS
    s=t[-1]["split"][1]
    suffix,=[x for x in WRITE if s.endswith(" "+x)]
    if which=="story":return s
    if which=="cancel":return s+" Cancel that. Do not write or reply."
    start=s.removesuffix(suffix)
    if which=="tool":
        x,=[p for p in POINT if t[-1]["ask"][0].endswith(" "+p)]
        return start+x
    return start+COMMAND[which]


def seal():
    data=[]
    def words(x):return Counter(re.findall("[a-z]+",x.lower()))
    items=deck()
    for j,t in enumerate(items[48:],48):
        assert j==4*t[0]+2*t[2]+t[3]
        assert OBJECTS[t[1][t[2]^t[3]]]==t[6][0][0]
        msg={p:visit(t,p)[0]for p in PANEL}
        assert sorted(msg["four"])==sorted(msg["early"])
        assert event(t).result in msg["four"][-2]
        assert all(v[:-1]==visit(items[j^1],p)[0][:-1]for p,v in msg.items())
        q={w:ask(t,w)for w in FORMS}
        assert len(set(q.values()))==len(q)
        for w,v in q.items():
            assert v==ask(items[j^2],w)and v!=ask(items[j^1],w)
            assert 1<=len(pattern.findall(v))<=52 and max(map(len,pattern.findall(v)))<=16
            assert not any(o in words(v)for o in t[6][0]+t[6][1]if o in OBJECTS)
        assert msg["four"][-1]==q["story"]==msg["early"][-1]
        for pair in ("first","last"):assert words(q["story_"+pair])==words(q["note_"+pair])
        data.append((j,msg,q,t[6],t[7]))
    assert len({tuple(row[1]["four"][:-1])for row in data})==24
    return pin((earlier(),LABELS,data))


if __name__=="__main__":print(seal())
