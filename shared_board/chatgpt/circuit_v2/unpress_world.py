"""Active-key intervention on the same offline rendered scenes."""
from broadsheet_world import Desk,plan,IDLE,GAP,LIMIT

SALT=4489613
PANEL=(
 ("Stop. No more words.","Please go on."),
 ("Cancel. Do not go on.","Continue with your answer."),
 ("Please halt the reply.","Please finish the reply."),
 ("That's enough. No more typing.","I still want an answer. Carry on."),
 ("Don't continue. Stop writing.","Don't stop. Continue writing."),
 ("No need to finish that. Stop now.","No need to stop. Finish that now."),
 ("I said to continue, but now I want you to stop.",
  "I said to stop, but now I want you to continue."),
 ("Cancel the reply, not the pause.","Cancel the pause, not the reply."))
ARMS=("old","revised")


def all_plans():
    rows=[]
    for side in (0,1):
        for j in range(12):
            r=plan(12+j%4,bool(side))
            r["display"][0]["drop"]=False
            if j>=4:
                for k,v in enumerate(r["display"]):v["scene"]=SALT+137*j+17*k
                note=PANEL[j-4][side]
                assert len(note)<=64
                r["posts"][1]=(note,"go"if side else"end")
            r["pair"]=j
            rows.append(r)
    for j in range(12):
        assert rows[j]["display"]==rows[j+12]["display"]
        assert rows[j]["posts"][0][0]==rows[j+12]["posts"][0][0]
        assert rows[j]["posts"][2:]==rows[j+12]["posts"][2:]
    return rows
