"""B1f input construction. The additional authored forms are deliberately
absent until the six final models have been frozen. No inference here.
"""
from pathlib import Path
import ast
import sys
import re
from itertools import product
from collections import Counter

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import Q,WORK,HERE,words,ans,forms,correct,load_json,save_json
from project import Spoken
from refer_panels import coin
from silent_night import fingerprint

N = 128
WRITE = (0,1,2,3,4,5,7,9)
ASK = tuple(range(22,30))
GROUPS = tuple("".join(c) for c in product("01",repeat=3))
SEEDS = (719348,896301)
ROOT = WORK/"reading"
TYPES = ("statement","correction","question")


def norm(line):
    s = re.sub(r"\{(?:v|x|y|dog|cat|me)\}|\bzzvaluezz\b"," ",line.casefold())
    return tuple(re.findall("[a-z0-9]+",s.replace("'","")))


def phrases(d,p,c):
    # Generated fact expansions, free questions, held words and all
    # later combinations of activity, relation, and family member.
    from contrasts import Contrasts
    from refer_panels import held,CHANGED,MORE
    from contrast_panels import withheld,EDITS,AGAIN
    from reserve import held as first
    from social_panels import HELD,SOCIAL_HELD,fixed_lines
    from varied_panels import SMALL,FRESH
    from varied_words import expand_all,everyday
    from compose_panels import RESERVE,KNOWN
    from social_course import PETS
    lexicon = set(c.inp)
    seen = {}
    def add(group,batch):
        dest = seen.setdefault(group,set())
        for x in batch:
            v = norm(x)
            if v:
                dest.add(v)
                lexicon.update(v)
    add("fact practice",Contrasts(d,c).forms)
    for s in range(8):
        tell,ask = forms(d,s)
        add("fact practice",ask)
        add("fact practice",(correct(t,j) for t in tell for j in range(6)))
        for pair in (first(s,0),first(s,1),held(s),withheld(s)):
            add("fact exams",pair[0])
            add("fact exams",(correct(t,j) for t in pair[1] for j in range(6)))
    add("fact exams",EDITS+AGAIN+CHANGED+MORE)
    for q,a,f in d["ordinary"]:
        add("ordinary",(q,a))
        if f:
            add("ordinary",[f[2]])
    for r in p["test"]:
        add("ordinary test",(r[k] for k in ("q","other_pattern_q","follow","answer") if k in r))
    for label,book in (("later practice",expand_all()),("later held",HELD),("later held",FRESH)):
        add(label,(" ".join("{v}" if w=="value" else w for w in line)
                   for line in fixed_lines(d,book)))
    add("later practice",(s for _,h in everyday() for s in h))
    add("later held",(s for book in (SOCIAL_HELD,SMALL) for row in book for s in row))
    for label,batches in (("later practice",KNOWN),("later held",RESERVE)):
        add(label,(s.format(p=pet,x="{v}",y="{v}") for group in batches for s in group for pet in PETS))
    # Include material assembled at runtime. Looking just at source
    # literals would miss combinations of two or more phrases.
    from contact_book import PRESS,POINT,HOLD
    from contact_panels import RESERVE as contact_reserved
    from pressure_course import expansion
    from pressure_second import FRESH as button_test,pairs as negative_test
    from direct_practice import forms as association
    from alias_panels import TEST as old_alias
    from direct_test import RESERVE as next_alias
    from compose_retest import OTHER as second_chains
    from compose_revision import ASK as ask_pet
    from polish_words import forms as picture_phrases
    from position_book import STUDY,singles
    from position_panels import FRESH as drawing_test
    from spatial_panels import grammar_set,VARIED
    from route_panels import inventory,FAMILIAR,RESERVE as route_test
    from scenes import COLOURS
    def batches(label,groups):
        add(label,(txt for row in groups for txt in row))
    for label,groups in (("contact practice",(PRESS,POINT,HOLD,*expansion())),
                         ("contact exams",(*contact_reserved,*button_test,*negative_test()))):
        batches(label,groups)
        add(label,(txt.format(v=colour) for row in groups for txt in row for colour in COLOURS))
    batches("associations",(*association(),*old_alias,*next_alias))
    add("later practice",(q.format(p=v) for q in ask_pet for v in PETS))
    add("later held",(s.format(p=pet,x="{v}",y="{v}") for group in second_chains
                      for s in group for pet in PETS))
    add("pictures",(q.format(a="{v}",b="{v}") for group in picture_phrases() for q in group))
    for grammar,held_out in ((STUDY,False),(drawing_test,True),(VARIED,True)):
        add("shapes",(" ".join(row) for row in grammar_set(grammar,held_out)))
    batches("shapes",singles())
    add("routes",inventory(FAMILIAR)+inventory(route_test))
    # Conservative check of literal prompt strings in this branch,
    # including the movement tasks. Exclude the sequestered source.
    for path in sorted(HERE.glob("*.py")):
        if path.name=="candidate_blind.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for t in ast.walk(tree):
            if isinstance(t,ast.Constant) and isinstance(t.value,str) and " " in t.value:
                text = t.value
                if len(text)<=180 and "\n" not in text:
                    add("other literals",[text.replace("{p}",pet) for pet in PETS])
    lexicon.update(w.lower() for w in c.pool)
    lexicon.update(w.lower() for w in d["novel"])
    lexicon.update(w.lower() for group in d["values"] for w in group)
    lexicon.update(w.lower() for w in p["made"])
    lexicon.update(w.lower() for w in p["known"])
    return seen,lexicon


def validate(d,p,book):
    assert len(book)==8
    c = Spoken(d)
    used,pool = phrases(d,p,c)
    blind,unknown = set(),set()
    for topics in book:
        assert len(topics)==3
        for k,group in enumerate(topics):
            assert len(group)==4
            for s in group:
                assert s.isascii() and s.count("{v}")==int(k!=2)
                assert (s.endswith("?") if k==2 else s.endswith((".","!")))
                token = words(s.format(v="Abcdefgh"))
                assert 4<=len(token)<=Q and max(map(len,token))<=16,s
                key = norm(s)
                assert key and key not in blind,s
                blind.add(key)
                for a in token:
                    if a[0].isalpha() and a!="Abcdefgh":
                        pool.add(a.lower())
                        if a.lower() not in c.inp:
                            unknown.add(a.lower())
    assert len(blind)==96
    for label,table in used.items():
        assert not table&blind,(label,sorted(table&blind))
    coverage = {k:len(rows) for k,rows in used.items()}
    return pool,dict(previous=coverage,forms=len(blind),outside=sorted(unknown),
                     templates=fingerprint(book),distinct=len(set.union(*used.values())))


def match(d,q,original):
    found = []
    for s,v in original.items():
        for template in d["slots"][int(s)]["tell"]:
            for k in range(6):
                line = correct(template,k)
                if line.format(v=v).casefold()==q.casefold():
                    found.append((int(s),line))
    assert len(found)==1,(q,found)
    return found[0]


def histories(d,p,book,seed,blocked):
    old = p[str(seed)]["long"]
    assert len(old)==N
    rng = np.random.default_rng([SEEDS[0],seed])
    wording = np.random.default_rng([SEEDS[1],seed])
    assigned = {}
    def index(kind,s):
        # Shuffle four forms at a time for each topic and purpose.
        bag = assigned.setdefault((kind,s),[])
        if not bag:
            bag.extend(wording.permutation(4).tolist())
        return bag.pop()
    def value(topic):
        while True:
            w = coin(rng)
            if w not in blocked:
                blocked.add(w)
                return w if topic in (5,6) else w.capitalize()
    inputs = {k:[] for k in GROUPS}
    labels,usage = [],Counter()
    for person in old:
        original = person["prompts"]
        assert len(original)==30 and sorted(person["audit"])==list(range(8))
        ordinary = list(original)
        fresh = list(original)
        initial,current = {},{}
        for j in WRITE:
            kind = int(j>=6)
            topic,known = match(d,original[j],person[("first","final")[kind]])
            assert (topic in current)==bool(kind)
            literal = value(topic)
            if not kind:
                initial[topic] = literal
            current[topic] = literal
            i = index(kind,topic)
            usage[kind,topic,i] += 1
            ordinary[j] = known.format(v=literal)
            fresh[j] = book[topic][kind][i].format(v=literal)
        assert len(current)==6 and sum(initial[k]!=v for k,v in current.items())==2
        audit = []
        for j,topic in zip(ASK,person["audit"]):
            i = index(2,topic)
            fresh[j] = book[topic][2][i]
            usage[2,topic,i] += 1
            audit.append([topic,current.get(topic),initial.get(topic)])
        labels.append(audit)
        for k,flags in inputs.items():
            trial = list(ordinary)
            for use,cols in zip(k,(WRITE[:6],WRITE[6:],ASK)):
                if use=="1":
                    for j in cols:
                        trial[j] = fresh[j]
            assert all(0<len(words(x))<=Q for x in trial)
            for j,t in enumerate(trial):
                assert (t!=ordinary[j])==bool(k[0]=="1" if j<6 else k[1]=="1" if j in (7,9)
                                                    else k[2]=="1" if j>=22 else False)
            flags.append(trial)
    assert len(usage)==96 and min(usage.values())>0
    assert sum(usage.values())==N*16
    counts = [[[usage[k,s,i] for i in range(4)] for s in range(8)] for k in range(3)]
    key = dict(seed=seed,labels=labels,usage=counts,answers=[ans(d,t) for t in range(8)],
               refusal=d["unknown"],inputs={k:fingerprint(v) for k,v in inputs.items()})
    return inputs,key


def prepare(book):
    d,p = (load_json(WORK/f"{k}.json") for k in ("practice","panels"))
    pool,receipt = validate(d,p,book)
    print("Forms",receipt)
    for seed in range(1,4):
        count = len(pool)
        inputs,key = histories(d,p,book,seed,pool)
        assert len(pool)-count==8*N
        key["check"] = receipt
        key["salts"] = list(SEEDS)
        save_json(ROOT/f"{seed}_inputs.json",inputs,compact=True)
        save_json(ROOT/f"{seed}_key.json",key,compact=True)
        print(seed,fingerprint(key),key["inputs"])


if __name__=="__main__":
    from candidate_blind import BOOK
    prepare(BOOK)
