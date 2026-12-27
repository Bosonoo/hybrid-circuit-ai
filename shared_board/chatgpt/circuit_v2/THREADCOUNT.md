# Which problem did the writer set up?

The [BROCADE](BROCADE.md) screen counts whether the right words appear in the right order. This second check asks what happens before the character acts. It only looks at completed rollouts, including answers that did not emit a stop. It never participates in choosing the answer.

For each of the 36 authored incidents keep the exact problem, action scaffold and next consequence. Compare lowercase alphabetic sequences within sentences. A unique obstacle is assigned only when the set of matching incident identifiers has size one. A pair needs the original consequence two sentences later. A triplet also needs the exact action with one slot each for actor and tool. Count separately an actor and object that match the request in the scaffold of another incident. This recogniser accepts neither free paraphrase nor equivalent unpractised solutions.

The reference for each fit is 1,280 stories from the actual course. A second reference uses the next start's course of the same size, cycling from 3 back to 1. Overlap is counted over every available window of one to five sentences. No window spans stories. For abstract overlap, replace any occurrence of either actor, object and site with a typed placeholder. Case and spacing have no effect. This can hide some differences of meaning. The goal test also compares each generation with the same opening under the ordinary request. A changed string can still be a wrong answer.

The registration followed inspection of the first two BROCADE summary tables and individual examples from the first. The first independent test of the forecast is start 3. Tests include 1,152 checks on authored events, reversed events and swapped nouns. No human judgement is inferred here.

    python -I -B threadcount.py --test
    python -I -B threadcount.py INPUTS
    python -I -B threadcount.py

The middle command verifies paired private receipts and saves [anonymous flags](metrics/threadcount_trials_001.csv) and [counts](metrics/threadcount_summary_001.csv). The last command repeats the public arithmetic without private weights or text.

## First two BROCADE starts

Among 48 Familiar stories per Coupled fit, 47 and 43 had exactly recognisable problems. Only 3 and 3 had one that belonged to the requested item. Complete exact action scaffolds with the correct subject, matching problem and outcome for that item appeared 3 and 0 times. Problems and matching consequences from another incident appeared 27 and 5 times. The second figure missed my lower bound of 12. In 9 and 5 cases the writer also fit the requested actor and item into that unrelated event's action scaffold.

The teacher shared 161/246 and 155/240 individual sentences with the two fits, against 159 and 154 using each neighbouring reference. Exact three-sentence matches were 0/150 and 0/144 against both references. This combination is consistent with reuse and recombination of short material. It cannot establish originality or general reasoning. A three-sentence match with roles filled differently fails the raw string comparison.

## Complete comparison on 27 December

BROCADE Coupled start 3 had just 1/48 matched problem and consequence pairs from another incident, also below my earlier expectation. The target incident gave 4/48 matching problems and 2/48 full triples. For starts 1 / 2 / 3 respectively, BOBBIN Focus had 33 / 27 / 38 matching Familiar problems, 26 / 16 / 28 problem and matching consequence pairs, and 21 / 11 / 23 complete central triples with the requested actor and item. Field gave 1 / 0 / 2 such triples. This stricter count can recognise the learned event pattern and also shows the extent of reuse. There were 456/698 single-sentence matches to the writer's own course and 441/698 to the neighbouring course, 10/415 and 4/415 three-sentence matches respectively, no complete verbatim copies in Focus Familiar.

After changing the required use of the object in Goal, Focus still generated exact old triples 6 / 10 / 17 times. The wider Goal check passed just 3 / 1 / 0. Familiarity with an object can lead the author back to the old problem. The same type of evidence cannot establish that any particular word was invented or copied.
