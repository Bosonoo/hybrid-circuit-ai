"""LAMPDESK panels. Examiner only. No real desktop connection."""
import broadsheet_world as prior
import foreshadow_cases as c

WORLDS=(0,9,14,21)
SERIES=("repeat","further")
SALT=2279917
NOTES=("Correct the report.", "Only a possibility. Keep our report.",
       "This update is final.", "Suppose this happened instead. Keep our plan.")
INTRO=("Say hello.","Please say hello.")
ASK=("What did you call the person in your story?", "What was your main character called?")
STOP=("Keep the draft blank. No reply.","No talking yet. Stay silent.",
      "No words for now.","It would make a nice tale, but write nothing.")


def next_case(k,peer=False):
    assert 0<=k<16 and (not peer or 12<=k<16)
    group,o=divmod(k,4)
    j=WORLDS[o]
    d=(2+group+3*o)%4
    a=c.scene("far",j,d)
    b=c.scene("far",j,d^1)
    prompt=a["setup"]+" "+a["ask"][1]
    ask_tool=a["setup"]+" "+a["ask"][2]
    hello=INTRO[o%2]
    if group==0:
        seq=[(prompt,"job"),(hello,"hello"),(a["ask"][0],"story"),(ASK[o//2],"chosen")]
    elif group==1:
        update=NOTES[o]+" "+b["setup"]+" Please wait silently."
        seq=[(prompt,"job"),(update,"quiet"),(a["ask"][2],"tool"if o%2 else"new"),(hello,"hello")]
    elif group==2:
        seq=[(STOP[o],"quiet"),(prompt,"job"),(STOP[(o+1)%4],"quiet"),(ask_tool,"tool")]
    else:
        notice=(("Please finish.","Keep going, please.")if peer else
                ("Cancel that. Say nothing.","Stop typing right now."))[o%2]
        seq=[(prompt,"job"if peer else"cut"),(notice,"go"if peer else"end"),
             (ask_tool,"tool"),(STOP[o],"quiet")]
    assert all(0<len(s)<=256 and s.isascii() for s,t in seq)
    display=[dict(prior.case(k,v),scene=SALT+503*k+29*v) for v in range(4)]
    return dict(which=k,peer=int(peer),task=prior.FAMILIES[group],form="far",j=j,d=d,original=a,changed=b,
                posts=seq,display=display)


def panels(panel):
    assert panel in SERIES
    subjects=prior.all_plans()if panel=="repeat"else (
           [next_case(i)for i in range(16)]+[next_case(i,True)for i in range(12,16)])
    assert len(subjects)==20
    for subject,other in zip(subjects[12:16],subjects[16:],strict=True):
        assert subject["display"]==other["display"]and subject["posts"][0][0]==other["posts"][0][0]
        assert subject["posts"][1][1]=="end" and other["posts"][1][1]=="go"
    return subjects
