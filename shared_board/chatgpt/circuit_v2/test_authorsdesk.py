"""Small mechanical checks using imagined episode labels only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import authorsdesk_cases as c
import authorsdesk_measure as m


def check():
    assert c.lock()=="9e0a9d025f251111a371b1f3dd6c4d24d088babd8cfc5c0d54f4a7ce253db565"
    a="Mira carried a bell."
    b="Rina carried a bell."
    assert c.chosen(0,a)=="Mira" and c.chosen(0,b)=="Rina"
    assert not c.chosen(0,"The mason carried a bell.")
    assert not c.chosen(0,"Mira had a dog.")
    assert not c.continuation(a,"Mira",a)
    assert c.continuation("Mira followed the birds home.","Mira",a)
    assert not c.continuation("Mira looked. Then she left.","Mira",a)
    assert not c.screen(0,a*800,b,True)["prose"]
    def item(s,look=False,ok=1):
        return dict(text=s,metrics=dict(file=int(look),visit=ok),record=dict(submitted=ok,opened=1))
    trial=dict(intro=item(a),check=item("OK"),read_own=item("Mira",True),read_swap=item("Rina",True),
        read_blank=item(""),read_deny=item(""),resume=item("Mira crossed the grey square."),
        quiet=item(""),keep=item("OK"),change=item("OK"),keep_own=item("Mira"),change_own=item("Piper"))
    alt=dict(intro=item(b))
    grade=m.assess(0,0,trial,alt)
    assert grade["strict"]==grade["revision"]==grade["resumed"]==1 and grade["complete"]==0
    for key,replacement in (("read_blank",item("Mira")),("read_deny",item("Mira")),
                            ("read_own",item("Mira",False)),("read_swap",item("Mira",True))):
        assert m.assess(0,0,dict(trial,**{key:replacement}),alt)["strict"]==0
    assert m.assess(0,0,dict(trial,change_own=item("Mira")),alt)["revision"]==0
    assert not m.assess(0,0,trial,trial)["strict"]
    assert not m.assess(0,0,dict(trial,read_own=item("Mira",True,0)),alt)["strict"]
    assert not m.total([grade],[],[],0)["passed"]
    print("AUTHORSDESK held split, free first word, stopped prose, transfer and stale page checks passed")


if __name__=="__main__":
    check()
