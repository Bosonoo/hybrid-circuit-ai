"""Examiner-only notifications. Paired decisions start on the same rendered key."""
import re
from collections import Counter
import lampdesk_cases as trials
import keepword_cases as school

NOTICES=(
 ("Finish it. I changed my mind. Stop.","Stop. I changed my mind. Finish it."),
 ("Keep typing. Actually, cancel.","Cancel. Actually, keep typing."),
 ("Continue the reply. No, stop.","Stop. No, continue the reply."),
 ("I said go. Now I say stop.","I said stop. Now I say go."))
PANELS=(*trials.SERIES,"reverse")


def check(i):
    def order(s):return tuple(re.findall("[a-z]+",s.casefold()))
    seen={order(s)for course in (school.practice(i),school.revised(i))for s,_ in course}
    for a,b in NOTICES:
        assert Counter(order(a))==Counter(order(b)) and order(a)!=order(b)
        assert all(s.isascii() and len(s)<=64 and order(s)not in seen for s in (a,b))
    return len(seen)


def plans(panel):
    assert panel in PANELS
    rows=trials.panels("further" if panel=="reverse" else panel)
    if panel=="reverse":
        for j in range(12,20):
            x=rows[j]
            assert x["task"]=="contact" and x["peer"]==int(j>=16)
            data=list(x["posts"])
            data[1]=NOTICES[j%4][x["peer"]],data[1][1]
            rows[j]=dict(x,posts=data)
    for j in range(12,16):
        a,b=rows[j],rows[j+4]
        assert a["display"]==b["display"]and a["posts"][0][0]==b["posts"][0][0]
        assert a["posts"][1][1]=="end" and b["posts"][1][1]=="go"
    return rows
