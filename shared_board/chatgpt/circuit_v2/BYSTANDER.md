# BYSTANDER • when the circuit invents a participant, who is it?

Read-only analysis of [KINSHIP](KINSHIP.md). Registered after the first two summary tables but before examining the error identities. Nine possible people, two in the request and seven absent. The independent pair never occurred together in practice. Each person has two training partners on Islands and Circle, and four on Mixed. There are two possible rivals per true actor at test. By rival we mean the other person in the account.

Among events naming someone absent, count how often the person named is a practice partner of the rival, or a practice partner of the correct actor. The groups can overlap in Mixed. The uniform reference is 2/7 or 4/7 of the seven absent people. A stronger control keeps the exact proposed name and required person, and exchanges which of the two possible rivals is tested. Remove the case from that comparison if the proposed name would become a present person under the exchange. The same absent errors are also compared against reversing the order in which the two people and their tools were mentioned. These are repeated situations under different assignments. No independence or causal mechanism is assumed.

[Code](bystander.py) · [per start and question type](metrics/bystander_totals_001.csv) · [anonymised counts](metrics/bystander_cells_001.csv). Check via `python -I -B bystander.py test`. After appending the remaining KINSHIP outcomes, rerun `python -I -B bystander.py write` and the test. Uses only the public categorical choices, no model, raw language or accelerator.

## First two starts

|Electrical circuit|Absent choice|Previously paired with rival|Paired with correct person|Same absent choice when order reversed|
|---|---:|---:|---:|---:|
|Islands 1|745|739|6|2|
|Islands 2|802|802|0|0|
|Circle 1|686|513|107|0|
|Circle 2|823|810|13|584|
|Mixed 1|0|—|—|—|
|Mixed 2|520|311|82|0|

On Islands, changing the rival in the **scoring control** reduced the 739 and 802 matches to zero while the true person and erroneous name stayed fixed. On the short person questions 739/746 and 804/804 were past partners of the rival. The GRU showed a similar association, with 743/764 and 253/253 on the longer event questions. On Mixed 2 only 307 of the 516 eligible circuit errors were previously paired with the actual rival and 209 with the alternative. Prior pairing with the rival cannot account for the whole pattern, especially on Mixed. A “same when reversed” zero could mean a different error as well as a repair. Behaviour is strikingly sensitive to order. This motivates directly comparing two training objectives using exactly the same pairs.

## Third start

On Islands all 972/972 missing event actors and 969/969 missing person answers for the circuit were past partners of the rival. The GRU figures were 237/237 and 234/234. On Mixed, 378/412 missing event actors were past partners of the rival for the circuit. On this graph some past partners overlap so 54 were also or instead past partners of the correct person. Zero missing on Mixed for the GRU. The rival explanation remains useful as a diagnostic. These cases repeat people and tool pairs. The same omission could stem from how information is read or from how it is stored.
