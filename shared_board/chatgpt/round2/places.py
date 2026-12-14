"""A little changing world. Only the user's utterances go into the network."""
from itertools import permutations, product
import numpy as np

ANIMAL = ("dog","cat","bird")
SPOT = ("red","green","blue")
WORDS = (ANIMAL,SPOT)
START = np.array(list(permutations(range(3))))
PAIRS = np.array(list(permutations(range(3),2)))
ACK = "Okay."
TELL = ("The {a} is on {b}.", "The {a} sits on {b}.", "Put the {a} on {b}.",
        "Now the {a} is on {b}.")
ACTION = (("The {a} and the {b} change places.", "Now the {a} and the {b} change places.",
           "Make the {a} and the {b} change places.", "The {a} and the {b} change places now."),
          ("The animals on {a} and {b} change places.", "Now the ones on {a} and {b} change places.",
           "Make the animals on {a} and {b} change places.", "The ones on {a} and {b} change places now."))
ASK = (("What colour is the {a} on?", "Where is the {a}?", "Which colour is the {a} on now?",
        "Where is the {a} now?"),
       ("Who is on {a}?", "Which animal is on {a} now?", "Who is on {a} now?", "What animal is on {a}?"))


def reply(direction,answer):
    return f"The {ANIMAL[answer]}." if direction else f"It is on {SPOT[answer]}."


def exchange(state,group,pair):
    """A simulator step, never an input feature."""
    before = np.where(group[:,None]==0,state,state.argsort(1))
    row = np.arange(len(before))
    u,v = PAIRS[pair].T
    after = before.copy()
    after[row,u],after[row,v] = before[row,v],before[row,u]
    return np.where(group[:,None]==0,after,after.argsort(1))


def answer(state,mode,index):
    row = np.arange(len(state))
    return np.where(mode==0,state[row,index],state.argsort(1)[row,index])


class Script:
    """String arrays for scoring, integer token arrays for practice. No structured model input."""
    def __init__(self,c=None,tell=TELL,act=ACTION,ask=ASK):
        q = (lambda s:c.ids(s)) if c else (lambda s:s)
        a = (lambda s:c.ids(s,True)) if c else (lambda s:s)
        self.tells = np.array([[[q(t.format(a=i,b=j)) for j in SPOT] for i in ANIMAL] for t in tell])
        self.acts = np.array([[[q(t.format(a=WORDS[m][i],b=WORDS[m][j])) for i,j in PAIRS]
                                for t in act[m]] for m in range(2)])
        self.asks = np.array([[[q(t.format(a=i)) for i in WORDS[m]] for t in ask[m]] for m in range(2)])
        self.responses = np.array([[a(reply(m,i)) for i in range(3)] for m in range(2)])
        self.ack = np.array(a(ACK))

    def script(self,rng,n,turns,held=False,changed=False):
        pick = rng.integers
        row = np.arange(n)
        index = pick(5,size=n)
        if held:
            index.fill(5)
        state = START[index]
        order = rng.random((n,3)).argsort(1)
        info,events,questions,solutions,types,mode,symbol = [],[],[],[],[],[],[]
        for j in range(3):
            who = order[:,j]
            info.append(self.tells[pick(len(self.tells),size=n),who,state[row,who]])
        for j in range(turns):
            group = pick(2,size=n)
            pair = pick(6,size=n)
            direct,key = pick(2,size=n),pick(3,size=n)
            form = pick(self.acts.shape[1],size=n)
            at = pick(self.asks.shape[1],size=n)
            new = exchange(state,group,pair)
            target = answer(new,direct,key)
            if changed and j==turns-1:
                # Only in the counterfactual scorer. Choose a different final
                # event of the same kind with a different true answer.
                candidates = pick(6,size=n)
                for _ in range(6):
                    test = exchange(state,group,candidates)
                    bad = answer(test,direct,key)==target
                    if not bad.any():
                        break
                    candidates[bad] = (candidates[bad]+1)%6
                assert not bad.any()
                pair,new = candidates,test
                target = answer(new,direct,key)
            events.append(self.acts[group,form,pair])
            questions.append(self.asks[direct,at,key])
            types.append(group)
            mode.append(direct)
            symbol.append(key)
            solutions.append(target)
            state = new
        return dict(info=np.stack(info,1),events=np.stack(events,1),q=np.stack(questions,1),
                    answers=np.stack(solutions,1),direction=np.stack(mode,1),group=np.stack(types,1),
                    start=index, query_id=np.stack(symbol,1))

    def practice(self,seed,j,n=24):
        rng = np.random.default_rng(441290+seed*11003+j)
        case = self.script(rng,n,6)
        initial = case["info"]
        row = np.arange(n)
        x = np.empty((n,15,16),np.int32)
        y = np.empty_like(x)
        x[:,:3] = initial
        y[:] = self.ack
        x[:,3::2],x[:,4::2] = case["events"],case["q"]
        y[:,4::2] = self.responses[case["direction"],case["answers"]]
        # Mix with delayed queries and initial-state questions. These use
        # different numbers of actions, never more than six.
        m = n//3
        count = rng.integers(0 if j<1000 else 1,7,size=m)
        if j<500:
            count[:m//2] = 0
        current = START[case["start"][:m]]
        for i in range(12):
            change = i<count
            group,key = rng.integers(2,size=m),rng.integers(6,size=m)
            d,k = rng.integers(2,size=m),rng.integers(3,size=m)
            event = self.acts[group,rng.integers(self.acts.shape[1],size=m),key]
            query = self.asks[d,rng.integers(self.asks.shape[1],size=m),k]
            x[:m,3+i] = np.where(change[:,None],event,query)
            current = np.where(change[:,None],exchange(current,group,key),current)
            y[:m,3+i] = np.where(change[:,None],self.ack,self.responses[d,answer(current,d,k)])
        return np.concatenate((x,y),axis=2).astype(np.int32)
