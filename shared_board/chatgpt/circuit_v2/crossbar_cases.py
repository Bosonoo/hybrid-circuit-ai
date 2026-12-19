"""Controlled directed associations. The live circuit receives words alone."""
import json
from hashlib import sha256
from random import Random

SALT=27038567
FAMILIAR=("tree book gold leaf song sun rain blue wind lake red sky sea key fire ship house stone "
          "dog bird black water cat cup star moon pink boat ring clock frog door park town wall hill "
          "light road friend school day night snow hat foot box cake bread shop plant plane home car rock "
          "fish window wolf city bridge girl boy child horse room").split()
UNSEEN=("swamp fern tunnel canyon pail kettle glacier helmet badge breeze scroll spark pebble "
        "maple market plough rail pier seal reef sparrow loom cart sword glove kite carrot turnip "
        "torch stool flask cape shaft puzzle wagon compass bowl iron wheel skate walnut elm anchor "
        "lily charm ant ribbon bottle shell lemon forest drum mirror gate attic bin doll skirt lamp "
        "plum beach branch harbor tub bud").split()
assert len(set(FAMILIAR))==len(FAMILIAR) and len(set(UNSEEN))==len(UNSEEN)
assert not set(FAMILIAR).intersection(UNSEEN)
NUM=("zero","one","two","three","four")


def layouts(r,pool,n,place):
    # Two paths and a single selected starting point. Only the matching at
    # one level changes. Same multiset of words, same position of clauses.
    a=r.sample(list(pool),2*(n+1))
    links=[(2*j+u,2*j+2+u) for j in range(n) for u in range(2)]
    r.shuffle(links)
    source=a[r.randrange(2)]
    direct=r.randrange(2)
    for k in range(2):
        swap=k^direct
        edges=[(a[p],a[q^int(swap and p//2==place)]) for p,q in links]
        yield source,edges


def end(source,edges,depth):
    by=dict(edges)
    for _ in range(depth):
        source=by[source]
    return source


def sentences(edges,style):
    forms=("{0} points towards {1}.","From {0}, the path continues to {1}.",
           "A step from {0} reaches {1}.","The exit from {0} takes you to {1}.")
    return " ".join(forms[style].format(*v) for v in edges)


def cases():
    r=Random(SALT)
    for depth in range(1,5):
        for i in range(64):
            pool=UNSEEN if i%2 else FAMILIAR
            place=(i//2)%depth
            style=((i//2)+i//8)%4
            twin=list(layouts(r,pool,4,place))
            assert twin[0][0]==twin[1][0]
            for j,(start,edges) in enumerate(twin):
                count=NUM[depth] if i%8<4 else str(depth)
                unit="step" if depth==1 else "steps"
                ask=(
                    f"Begin at {start}. Give the word you reach in {count} {unit}. Nothing more.",
                    f"Only the final word please. Leave {start} and go {count} {unit}.",
                    f"Moving {count} {unit} from {start}, where do you land? Just one word.",
                    f"Tell me the endpoint after {count} {unit}, starting at {start}. Word only.")[i//4%4]
                map_text=sentences(edges,style)
                direct=map_text+" "+ask
                later=map_text+" Please say OK if you received these directions."
                pause=(("Tell me just the opposite of hot.","cold"),
                       ("How much is two plus two? Just a digit.","4"),
                       ("Say just the word green back to me.","green"),
                       ("Is a fish a bird? Give me a yes or no.","no"))[i//8%4]
                answer=end(start,edges,depth)
                yield dict(depth=depth,pair=i,side=j,novel=i%2,changed=place+1,
                           start=start,edges=edges,one=direct,map=later,second=pause[0],
                           question=ask,reply=pause[1],target=answer)


def proof():
    rows=list(cases())
    assert len(rows)==len({v["one"] for v in rows})==512
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        assert len(a["edges"])==len(b["edges"])==8
        assert a["target"]!=b["target"] and a["question"]==b["question"]
        assert a["second"]==b["second"]
        assert sorted(a["one"].split())==sorted(b["one"].split())
        assert sum(x!=y for x,y in zip(a["edges"],b["edges"],strict=True))==2
    return sha256(json.dumps(rows,sort_keys=True,separators=(",",":")).encode()).hexdigest()


if __name__=="__main__":
    print(proof())
