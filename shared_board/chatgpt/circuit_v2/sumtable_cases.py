"""SUMTABLE. Frozen answer deck for the writers in SABLE."""
from itertools import product
NUMBERS="zero one two three four five six seven eight nine ten eleven twelve".split()
OFF={(2,3),(3,2),(4,2),(2,4),(1,2),(2,1),(2,2),(5,1),(1,5)}
FRAMES=("Say the sum of {} and {}.","{} plus {}?","What is {} plus {}?",
        "Before we go on, what is {} plus {}? Just say the number in words.",
        "What total do you get from {} and {}? One word.",
        "Please add {} to {}. Answer in words.")


def cards():
    q=[]
    for frame,x,y in product(range(6),range(1,7),range(1,7)):
        group="seen" if (x,y)not in OFF else "missing" if x+y==3 else "held"
        words=FRAMES[frame].format(NUMBERS[x],NUMBERS[y])
        q.append((frame,x,y,group,words))
    assert len(set(z[-1]for z in q))==216
    return q
