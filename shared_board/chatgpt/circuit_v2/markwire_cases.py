"""MARKWIRE. Independent chronological fixtures and fully checked lower examples."""

def build(n,opening,pairs):
    assert 0<=opening<n
    words=[int(i==opening) for i in range(n)]
    state=[opening]
    for t,(a,b) in enumerate(pairs,1):
        assert 0<=a<n and 0<=b<n and a!=b
        words[a]+=1<<t
        words[b]+=1<<t
        k=state[-1]
        state.append(a if b==k else b if a==k else k)
    return tuple(words),tuple(state)


def competing(t,u,v):
    """Two realizable words. Sites 2 and 3 are reserved for the two tests."""
    N=1<<(t-1)
    assert 0<=u<v<=N
    waiting=v<N
    opening=4 if waiting else 1
    pivot=(u^v).bit_length()-1 if waiting else -1
    pairs=[]
    for j in range(t-1):
        a,b=(u>>j)&1,(v>>j)&1
        if a and b:
            pairs.append((0,1))
        elif a or b:
            pairs.append((int(b),4 if j==pivot else 5))
        else:
            pairs.append((5,6))
    w,o=build(7,opening,pairs)
    assert (w[0],w[1])==(2*u,2*v if waiting else 1) and o[-1] in (0,1)
    assert (w[2],w[3])==(0,0)
    return opening,pairs


def example(t,u,v):
    opening,pairs=competing(t,u,v)
    first,second=[],[]
    for a,b in ((0,1),(1,0)):
        w,truth=build(7,opening,pairs+[(2,a),(3,b)])
        first.append((w[2]%(1<<(t+1)),int(truth[-2]==2)))
        second.append((w[2],w[3],truth[-1]))
    assert first[0][0]==first[1][0] and sum(z[1] for z in first)==1
    assert second[0][:2]==second[1][:2] and {z[2] for z in second}=={2,3}
    return second


def forward(w,T):
    assert sum(q&1 for q in w)==1
    tape=[tuple(int(a&1) for a in w)]
    for j in range(1,T+1):
        before=list(tape[-1])
        a,b=(i for i,h in enumerate(w) if h>>j&1)
        before[a],before[b]=before[b],before[a]
        tape.append(tuple(before))
    return tape


def paired(k):
    # Deliberately overlapping and repeated contacts.
    ring=tuple((j%4,(j+1)%4) for j in range(k))
    two=tuple([(0,2)]*k)
    fan=tuple((0,j+1) for j in range(k))
    swing=tuple((j,j+1) for j in range(k))
    return (build(5,1,ring)[0],build(4,0,two)[0],
            build(k+1,0,fan)[0],build(k+1,0,swing)[0])
