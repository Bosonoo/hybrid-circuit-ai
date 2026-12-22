"""THROUGHLINE. The separate line contributes to the opening and stays outside the late clock."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from throughline_scores import measure,task


def test():
    cases=task.cases("single")
    a=cases[0]
    b=cases[4]
    x=dict(opening={"text":"Lala is a "+a["job"]+"."},story={"text":a["item"]+" "+"go "*899+a["item"]+".","reason":"end"})
    d=measure(x,a,cases,"Lala",0)
    assert d["hundred_both"]==d["retained"]==d["first_original"]==1
    assert d["first_both"]==d["late_job"]==d["late_original"]==0
    alt=measure(x,b,cases,"Lala",4)
    assert alt["hundred_both"]==alt["retained"]==0 and alt["hundred_other_job"]==1
    y=dict(story=dict(text="Lala is a "+b["job"]+". "+a["item"]+".",reason="length"))
    z=measure(y,a,cases,"",0)
    assert z["first_job"]==0 and z["first_other_job"]==1
    assert z["hundred_item"]==1 and z["eligible"]==z["submitted"]==z["named"]==0
    print("Opening, independent late clock, changed assignment, short and failed trials checked")


if __name__=="__main__":
    test()
