"""Match the original batch limits and exact input budget before any FORESTAGE fit.

For each object draw cycles over 14 new aims. Map the 14 edges to the
available paired lesson slots. A match must fit the *original* padded
width in both orientations actually used by the teacher. Keep the first
match for each possible input count, then combine counts across tools.
The only model artifact here is the tokenizer. No examination item or
model outcome enters the assignment.
"""
from pathlib import Path
from collections import Counter,defaultdict
import random,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import playroom_cases as p
from forestage_tales import MORE
ATTEMPTS=384


def free(i):
    total=Counter()
    unused=defaultdict(list)
    for j in p.SPECIAL:
        obj,a,b,_,_=p.order(i)[j]
        total[obj,a,b]+=1
        if total[obj,a,b]>2:unused[obj].append(j)
    assert len(total)==36 and set(total.values())=={6,8}and len(unused)==12
    assert sum(map(len,unused.values()))==168 and all(len(v)==14 for v in unused.values())
    return unused


def sizes(i,lex,obj,j):
    task,_,w=p.training(i,j,lex,"aligned")
    rows=task[2:4]
    item,a,b,_,opposed=p.order(i)[j]
    assert obj==item
    pair,bit=p.ITEMS[obj]
    old=[p.SET[pair][n]for n in (a,b)]
    def unit(v):
        u,z=v.split("~")
        return len(lex.ids(" "+u))+len(lex.ids(z+"."))
    def story(q):
        x=q.act if hasattr(q,"act")else q.acts[bit]
        return len(lex.ids(" "+q.problem))+unit(x)+len(lex.ids(" "+q.effect if hasattr(q,"effect")else" "+q.end))
    def goal(q):return len(lex.ids(" "+q.goal))
    offset=(1+opposed)*sum(goal(q)for q in old)
    capacities=[]
    for turn in rows:
        x=next(x for x in old if x.problem in turn[1][1])
        use=goal(x)+opposed*goal(old[1-old.index(x)])
        capacities.append(w-len(lex.package(turn)[0])+use+story(x))
    g=list(map(goal,MORE[obj]))
    y=list(map(story,MORE[obj]))
    table={}
    for k in range(14):
        for l in range(14):
            if k==l:continue
            words=(1+opposed)*(g[k]+g[l])-offset
            a,b=y[k]+g[k]+opposed*g[l],y[l]+g[l]+opposed*g[k]
            if a<=capacities[0]and b<=capacities[1]:table[k,l]=words
    assert table,(i,obj,j,capacities)
    return table


def assign(r,cost,cycle):
    edges=list(zip(cycle,cycle[1:]+cycle[:1]))
    choices={}
    for j,m in cost.items():
        choices[j]=[k for k,(a,b)in enumerate(edges)if (a,b)in m or (b,a)in m]
        if not choices[j]:return
        r.shuffle(choices[j])
    owner={}
    def insert(j,used):
        for k in choices[j]:
            if k in used:continue
            used.add(k)
            if k not in owner or insert(owner[k],used):
                owner[k]=j
                return True
        return False
    for j in sorted(cost,key=lambda v:len(choices[v])):
        if not insert(j,set()):return
    assert len(owner)==14
    result={}
    for k,j in owner.items():
        a,b=edges[k]
        if r.randrange(2):a,b=b,a
        result[j]=(a,b)if (a,b)in cost[j]else(b,a)
    price=sum(cost[j][u]for j,u in result.items())
    return price,result


def schedule(i,lex):
    steps=free(i)
    options={0:{}}
    for n,obj in enumerate(MORE):
        cost={j:sizes(i,lex,obj,j)for j in steps[obj]}
        r=random.Random(4412227+761*i+1327*n)
        local={}
        for _ in range(ATTEMPTS):
            win=assign(r,cost,r.sample(range(14),14))
            if win:local.setdefault(*win)
        assert local,(i,obj)
        choices={}
        for left,earlier in options.items():
            for right,added in local.items():
                if left+right not in choices:choices[left+right]={**earlier,**added}
        options=choices
    assert 0 in options,(i,min(options),max(options))
    result={j:options[0][j]for j in sorted(options[0])}
    assert len(result)==168 and 1 not in result
    return result


def serial(data):
    return "".join(chr(ord("a")+t)for j in sorted(data)for t in data[j])


if __name__=="__main__":
    for k in (1,2,3):
        d=schedule(k,p.Lexicon(Path(sys.argv[1]),k))
        print(k,p.pin(d),serial(d),flush=True)
