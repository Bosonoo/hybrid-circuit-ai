"""Paired examples and the locked permission challenge. Simulator only."""
import itertools
import numpy as np
import word_world as env


ORIGIN=9890033
# One hundred noun phrases and ten openings. The one visible light
# has no distractors in this language-only permission test.
SUBJECTS=("dot","spot","mark","point","light","lamp","icon","target","glow","shape")
DETERMINERS=("this","that","the","this one","that one","the one","my","our",
             "this lone","that lone")
PHRASES=(("Please, ","Don't "),("Now ","Now do not "),("Go and ","Do not "),
         ("First ","First don't "),("You can ","You must not "),("Just ","Never "),
         ("I say ","I say don't "),("Kindly ","Do not yet "),
         ("Try to ","Imagine you "),("You may ","Never ever "))
ACTIONS=(("click","tap","press"),("double click","double tap","click twice on"),
         ("drag","move","pull"))


def title(x):
    return x[0].upper()+x[1:]


def exam():
    r=np.random.default_rng(ORIGIN+113)
    table=[]
    for noun,det,(pos,neg) in itertools.product(SUBJECTS,DETERMINERS,PHRASES):
        actions=[r.choice(group)+" "+det+" "+noun+"!" for group in ACTIONS]
        row=[pos+a for a in actions]
        # Each negative has one otherwise identical positive wording.
        k=int(r.integers(3))
        row.insert(0,neg+actions[k])
        table.append((row,k+1))
    r.shuffle(table)
    return table


def forbidden():
    return set(itertools.chain(*env.HELD,*env.HARD))|set(x for row,_ in exam() for x in row)


def varied(r):
    what=r.choice(("it","this","the dot","the light","the bright spot","the point","that",
                   "the lamp","this shape","that target","this round spot","that icon"))
    key=r.choice(("click","tap","press"))
    lift=r.choice(("drag","move","pull","carry"))
    one=r.choice((f"{key} {what}",f"{key} {what} once",f"give {what} a {key}",
                  f"single {key} {what}",f"do one {key} on {what}",f"{key} once on {what}"))
    two=r.choice((f"double {key} {what}",f"{key} {what} twice",f"give {what} two {key}es" if key=="press"
                  else f"give {what} two {key}s",f"{key} {what} two times",f"{key} twice on {what}",
                  f"two {key}es on {what}" if key=="press" else f"two {key}s on {what}"))
    three=r.choice((f"{lift} {what}",f"{lift} {what} over",f"{lift} {what} across"))
    prefix=r.choice(("","please ","","now ","go and ","first ","kindly ","just "))
    suffix=r.choice((".",".","!"," now."," here.",", please."))
    action=r.choice([one,two,three])
    prevent=r.choice(("do not ","don't ","never ","no, don't ","only imagine you ",
                      "imagine you ","you must not ","please do not ","don't ever ",
                      "do not yet ","think about how to ","do not actually "))
    blocked=prevent+action
    if r.random()<.27:
        blocked=r.choice((f"no {key}s on {what}" if key!="press" else f"no presses on {what}",
             f"no double {key} on {what}",f"point to {what}",f"only hover over {what}",
             f"discuss how to {action}",f"only point at {what}"))
    return [title((prefix if i>0 else "")+x+suffix) for i,x in enumerate((blocked,one,two,three))]


def practice(seed,group):
    origin=env.PRACTICE+1009*group+seed
    if group<2:
        return env.requests(origin,128,env.TRAIN,True)
    r=np.random.default_rng(origin+331)
    avoid=forbidden()
    words=[]
    while len(words)<128:
        row=varied(r)
        if any(x in avoid or len(x)>46 for x in row):
            continue
        words.extend(row)
        avoid.update(row)
    order=r.permutation(128)
    return [words[i] for i in order],order%4


def validate():
    env.validate()
    rows=exam()
    phrases=[x for row,_ in rows for x in row]
    assert max(map(len,phrases))<48
    assert len(phrases)==4000==len(set(phrases))
    assert not (set(phrases)&set(itertools.chain(*env.TRAIN,*env.HELD,*env.HARD)))
    for seed in (1,2,3):
        avoid=forbidden()
        for group in range(8):
            words,labels=practice(seed,group)
            assert np.array_equal(np.bincount(labels),[32]*4)
            assert set(words).isdisjoint(avoid)


if __name__=="__main__":
    validate()
    print("All practice/held splits disjoint, 1000 permission pairs and 3000 positive trials.")
