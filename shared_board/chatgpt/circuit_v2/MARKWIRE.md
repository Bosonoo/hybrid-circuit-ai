# MARKWIRE | The cost of a continuous history in a noisy exchange

30 December 2026 UTC. This is a mathematical follow-up to [SMOOTHWIRE](SMOOTHWIRE.md), [REEDWIRE](REEDWIRE.md) and [PAIRWIRE](PAIRWIRE.md). The question here concerns error **on a measurement**, throughout a sequence of exchanges. Distinguish postprocessing errors on the scores and exact decoding in a channel model with discrete internal comparisons. No change to any fitted model, training result or previous gate.

## Model and result

One token at n anonymous sites. At each of T events two distinctly located sites are marked and exchange their bits. Each site knows its own opening bit and learns its own marks one event at a time. It has a shared clock. At event t allow m_t ≥ 1 scalar uses. Each site emits a number from 0 to 1. All observe the same arithmetic mean plus a common error, which can be chosen separately after each use, in [−δ_t/n,δ_t/n]. Earlier readings may influence later transmissions. A state or message is a continuous function of its real inputs on a neighborhood of the limiting trajectories as 1/n tends to zero. Own flags and the clock can select different maps. There are no further public bits. All computation, widths and constants are fixed as n varies. There is no pair addressing or output comparator fed back to the sites. A final sign is judged externally. The shared scale x=1/n is initially known from an exact mean of the opening bits. A later variant adds error there too.

Require every site to have a strictly positive score if it holds the token and a strictly negative score otherwise, after each event, for every admissible history and error. A measurement is one scalar, including when several scalars together describe a code. Define

    Q_t = 2^(t−1) + 1
    L_t = smallest integer L ≥ 1 with (L+1)^m_t ≥ Q_t.

If unmarked senders emit zero, the **supremum common δ** is

    min over t of 1/(2 L_t).

For separate radii, every strictly smaller radius at every event is sufficient. Any larger radius at a single event makes the requirement impossible. The upper bound at event t needs only local success at that event. Earlier uses need only be finite and regular. We do not assert attainability at a boundary. In particular a single scalar per exchange gives supremum 2^(−T). Silence of unmarked sites can be replaced by any common public baseline there.

If unmarked senders may vary their transmissions freely with their own records, 1/L_t is still an upper bound. In fact with a fixed horizon, one scalar per event and a common radius, this upper bound is sharp, as shown below. If even the initial mean is corrupted with the common bound δ/n, the silent construction below works at all radii strictly below min_t 1/(6 L_t+1). If the constant unmarked signal is one half, the sufficient bound improves to min_t 1/(4 L_t+1). The known-scale comparison is more permissive about observations, so its converses still hold.

## Why so many signals are necessary

**Vanishing fraction.** Up to time t, at most 1+2t sites have a nonzero record. For any fixed history with a growing number of empty sites, their mean tends to the send of the common empty trajectory. Even a common error of size δ/n tends to zero. Induction over all uses shows that the limiting public transcript is independent of the history. Each private limiting state at any stage depends only on that site's own flags. These conclusions allow continuous memory and within-event feedback. They would be false for a hard threshold that refreshes a scaled bit to a full unit before sending, or an input of n to such a block.

**Competing histories.** Consider the local records just before event t. Take all 2^(t−1) words of previous marks for a site that started empty. Include also the opening holder that has never been marked. Any two different records in this list can belong to distinct sites U,V in a common prefix with one of them now holding the token. If one has always held the token, realize the other's marks with empty partners. Otherwise take the last previous event at which the words differ. Keep the token at an outside site until then. Transfer it to the unique one of U,V marked at that event. At all later events U,V either trade together or neither participates. Two spare empty sites suffice to realize earlier single marks and empty pairs. Participants reserved for the test may be kept empty and unmarked.

**Separation.** Append either U with a fixed empty site J or V with J. The two histories require opposite bits at J. Through any identical transcript the other sites, including J, behave identically in the two runs. For each use at t consider a record's limiting send if marked minus its limiting send if unmarked. This defines one vector per record, independent of the common prefix chosen for its particular rival. The n-fold difference between the two clean means converges, coordinate by coordinate, to the difference of the two increment vectors. Only U,V contribute to it. If all coordinate differences were strictly smaller than 2δ_t in absolute value, the two intervals of receipts would overlap at every use for all sufficiently large n. Choose their midpoints sequentially. The finite number of earlier choices does not alter the limit. Then J, seeing identical local flags and identical receipts, could not give the two different answers.

The vectors therefore have pairwise maximum-coordinate distance at least 2δ_t. For silent sites they lie in a cube of side one. Divide each axis into L_t equal parts using any consistent boundary convention. Since L_t^m_t < Q_t, some pair lies in one box, of diameter at most 1/L_t in that metric. A common baseline translates the cube. Variable unmarked sends give side two. This proves the required upper bounds.

## Matching construction by going back through trades

Consider the literal local record just before event t. Replace it by a code with fewer possible symbols as follows.

1. A holder from the opening who has never participated has special symbol N=2^(t−1).
2. For an initially empty site use its mark bits as a binary integer in [0,N−1], earliest bit least significant.
3. For the opening holder that has already participated, remove its first participation from those bits and treat it as initially empty.

Rule 3 is valid because the opening holder necessarily gives its token away on its first trade. Immediately afterwards its bit is zero. Its entire earlier history can now be replaced, **for the purpose of finding this bit**, by the history of a continuously empty site through that trade. Whenever a mark survives the replacement, the part of the encoded word strictly before it is exactly the encoded record of the real site at that earlier moment. Removing the first mark from every site would break the argument.

Map these Q_t symbols injectively into m_t base-(L_t+1) digits. Each marked sender broadcasts each digit divided by L_t, the others zero. The observed value multiplied by L_t is within L_t δ_t x of x times the sum of the two digits. Store all the readings. The marks and codes used for sending depend only on actual local history.

To answer, start with the site's own transformed record **including** the event in question. Walk the events backwards. If the latest retained flag is zero, skip that event. If one, subtract the corresponding prior digit vector of the current record from the recovered sum of the two digit vectors at that event. This gives the prior record at the other participant. Continue from it. After the opening is reached, use its opening bit. Each retained exchange sends the search to precisely the participant that supplied the current bit. A deleted first contact is correctly bypassed. A convenient alternative proof is induction on the length of the transformed word. Only paired sums are observed in the global measurements. The executor does not observe their identities.

All receiver operations can be continuous. For digits with clean sum j, measure a number y with |y−jx| ≤ ρx for some ρ<1/2. A clipped linear tent

    max(0, min(x, (x/2−|y−jx|)/(1/2−ρ)))

returns x in the correct interval and zero at every other allowed digit. In the finite table of operations one may use a one-hot representation scaled by x. On values 0,x, conjunction, negation and disjunction are min, subtraction from x and max. For each coordinate decode by a sum of disjoint tests. All of these operations can be made with rectifiers and affine maps. Output ±x. No internal division by x, observation of a previous decision or discontinuous comparator is used. For a single scalar a more efficient implementation recovers only the partner word by subtracting the scaled self-code before decoding. A binary greedy decoder with ramps of width (1−2ρ)x takes t steps. A terminal answer then takes O(T²) rectified operations and O(T) local registers. Repeating the computation independently for every prefix is sufficient.

With opening error, let X be the observed opening mean. A scaled sum jX is the new decoding center. Since j≤2L_t, the error relative to this center is at most 3L_t δ x, and X≥(1−δ)x. With the common baseline one half, subtract one half before multiplying and then add L_t X. Now the absolute centering error uses |j−L_t|≤L_t. This gives 2L_t δ x instead. Either bound ensures the required relative radius below one half under the stated conditions. The resulting scores are ±X.

## Terminal ranking

If only the identity of the top site after T trades matters, use the sign procedure through T−1. At the last step give the unmarked old holder three units, a marked formerly empty site one unit, others zero, in units of the observed opening scale. This needs no message at the last step. At one trade it is already sufficient without any measurement apart from the scale.

There is also a partial converse for T≥2. Use the competing prefixes at T−1. Reserve empty sites J and K. Complete one history with (U,J) then (V,K) and the other with (V,J) then (U,K). J and K have fixed local records but their required relative order reverses. Use a vector of limiting send differences between final two flags 10 and 01, truncated causally for the first event. Exactly as before, only U,V contribute to the difference of the means along a common transcript. For silent unmarked sites each coordinate lies in [0,1] or [−1,0]. A common public baseline only translates that box. For arbitrary sends the side is at most two. Thus with common δ the packing argument uses Q_(T−1) points in m_(T−1)+m_T dimensions. This is weaker than the local result. With one use per event, an exponential loss still follows. We have no matching rate here.

## Boundary with earlier results

A protocol in [PAIRWIRE](PAIRWIRE.md) that uses an exact discrete local decision after each exchange can refresh that bit for the next send. The continuity condition here prevents that operation. Conversely, local signs accurate at scale 1/n with rectifiers and no noise do not give a constant tolerance in units of 1/n as the horizon grows. A terminal score-margin theorem concerns an adversary acting on scores. It does not establish these channel bounds. The elementary packing step and decoding another sender from a sum given one's own contribution are standard. The contribution proposed here is the specific full collection of competing records, its matching deletion rule and backward protocol, and the resulting sharp threshold in this recurrent channel.

## The last question and an extra unobserved trade

For the silent model, the same sharp bounds on every m_t hold if only the final **local** bits are required. After the competing pair at t, fill every remaining event with trades between two other sites. Neither U nor V participates again. The unaffected sites receive identical public observations and the two affected sites are silent. Hence the matched transcript can be continued exactly, but J must still give two opposite answers. The proof also works with a common fixed baseline at unmarked sites. It does not justify the same padding argument if those sites can send arbitrary messages. Existence of two spare sites is harmless because success is required uniformly as n grows.

A variant gives a sharp **rank** statement as well. Require just one correct ranking after a further, previously unknown trade at T+1, with no communication on that trade. For the upper bound, recover the local signs through T and apply the no-message ranking rule to that last trade. For necessity, use any of the preceding competing prefixes and pad through T as above. At T+1 trade the one of U,V that was untouched at the test event with K, in each of the two worlds. The two possible holders are J and K. Their local flags and public observations agree between worlds. This makes the two opposite required rankings impossible. The reserve sites are not used in the padding. The last trade is always a valid exchange. No inspection after the trade is available.

## Two or more identical tokens

Instead of one opening one, allow any fixed known number k≥2 of opening ones with all remaining bits zero. There is no restriction on collisions. Swapping equal bits is a valid trade. Require every final local bit. The sharp formula for silent unmarked sites now holds with

    Q_t = 2^t.

In particular the scalar critical radius is 1/(2(2^T−1)) compared with 1/2^T for a single opening one. The vanishing fraction argument survives because k is fixed. The opening scale x is obtained by dividing the initial mean by k.

Use the entire set of distinct private words including the opening bit. Pick two different words. If their mark patterns agree then the opening bits are opposite and stay so under their common trades. Otherwise take the last event at which their marks differ. Realize the earlier prescribed flags using both together, one with an outsider, or neither, as required. At the last difference, exchange the uniquely marked site with an outsider whose current bit differs from that of the unmarked one. Such a site always exists. If the unmarked one is zero then at most one of the opening ones is at the other site and at least one remains outside. If one, there are enough zeros for all large n. Reserve J and any needed padding sites apart from those used in the construction. Now the two bits differ and their later marks agree. The lower bound follows by the same coupling.

For the upper bound, use the literal code, with the opening bit in the units position and every mark in its chronological position. Do not erase any of the initial record. Work backwards through the sums exactly as before. After the last backward step each site has found the true opening bit of the record now there. Assuming a known inventory, obtain x via the arithmetic mean of the indicator of a nonbackground opening divided by its known count. The proof for an exact scale extends to a fixed alphabet of size q≥2 with a background symbol and at least two but only finitely many copies of each other symbol. Here use q·2^(t−1) words, the literal opening symbol plus its marks. The same two-site argument applies with inequality of symbols replacing opposite bits, and the observer requires correct local recovery of each symbol. A singleton nonbackground symbol and no other nonbackground symbol is the special setting that permits the earlier deletion.

The last-trade padding and the repeated-token construction so far use only the zero or common idle send. The terminal-rank statement with the additional trade concerns the single-token setting. No assumption of uniquely identifiable physical tokens is needed for the repeated-symbol result.

## The scalar gain from variable unmarked sends

With exact x and one use per event, require only the final local output or demand correct local outputs at every event. With any fixed horizon T, the **supremum common radius allowing private unmarked signals** is 1/N where N=2^(T−1) for a single opening token. The converse uses the last event alone. This is an exact factor two over the silent case. At T=1 the statement includes all δ<1. The proof below is for common radii, and makes no optimality claim for a variable-idle vector of arbitrary unequal widths and per-event radii.

Let P be the largest code at an event, C the sum at the marked pair, and S the sum of codes over all sites **before** that event. A marked site sends c/P and an unmarked site sends 1−c/P. From receipt y and a locally reconstructed scaled total xS, form

    z = (P(y−1) + 2Px + xS)/2.

Its distance from xC is at most Pδx/2. This is the gain from having all sites transmit. With δ<1/N this gives separation whenever P≤N. The remaining problem is reconstructing xS without being told anyone else's flags.

For j<T use the literal word as an integer code, with initial bit first in the least significant position. Put N_j=2^(j−1), P=2N_j−1. This fits because j<T. Each previous mark came at a pair of sites. Thus S=1+4(N_j−1), a constant. Decode the sum into its bits at scale x. Its low bit b_j is exactly the flag of the opening holder at event j since no second opening one exists. This reveals every earlier participation of that site. Let d be the first such participation, when one exists. Convert the earlier literal sums to sums under the deletion code:

* The sum of mark integers alone is (C−b_j)/2.
* At j=d add N_j, the special symbol of the as-yet unmarked opening holder.
* At j>d with b_j=1 subtract 2^(d−1) instead, since that digit of the opening holder's record was deleted.

The tests are on scaled bits. Positions d and products of flags can be recovered with finite one-hot conjunctions and subtraction from x. For instance store u_j=min(x b_j, x−sum of earlier u). The correction to the jth scaled sum is N_j u_j−sum_{i<j} 2^(i−1) min(u_i,x b_j). All earlier sums are now exact at scale x. An answer requested early uses just the available initial segment.

At T use the deletion code. P=N, S=2(N−1)+N if there was no earlier hit, otherwise S=2(N−1)−2^(d−1). This last total is known at scale x from the earlier low bits. Decode using the backward construction. Using the deletion code on *all* events and assuming the opening location is known would be unjustified. In particular, if two initially empty sites trade first, a reduced sum of 2 on the next event could mean those same two sites, or two unmarked sites including the opening holder.

For the repeated-symbol model with q symbols and at least two copies of each rare symbol the scalar result allowing private unmarked sends is simpler. Use P=q·2^(j−1)−1 and the literal code c=a+q w, with opening symbol a in [0,q−1] and previous mark integer w. Then S equals the known sum of opening symbols plus 2q(2^(j−1)−1). This proves the sharp supremum common δ=1/(q·2^(T−1)−1). There is no special symbol and every digit of the opening code is retained. Counting sums or numbers of bits in these formulas concerns the design of continuous maps. Neither an exact real-valued digital latch nor access to the true noise is an input to a sender or receiver.

## Reproduce the finite checks

Run with assertions enabled and a standard Python interpreter. The main argument ranges over all histories and populations. These finite checks are designed to detect errors in the constructions, and make no guarantee by sampling.

```
python -I -B test_markwire.py
python -I -B markwire_check.py
python -I -B markwire_check.py --reverse
python -I -B markwire_extension.py
python -I -B markwire_extension.py --reverse
```

* [Main checks](markwire_check.py) compared a symbolic local backward decoder with forward swaps on all 209,337 histograms through six events, each with a spare, totalling 1,556,036 site scores. There were 43,946 distinct competing pairs by event through nine, 4,095 adjacent scalar collisions for the particular code through twelve and 16,428 endpoint probes of its binary ramp decoder, including x=1/(10^18+3). The continuous rational procedures passed 92,688 score checks, including every prefix of every histogram through three, four structured histories per horizon thereafter through twelve, and separate tests with opening errors. The finite lookup uses up to three channels through four events. The single channel greedy decoder runs through twelve. Reversing order reproduced the four complete tables. Times were 60.015 and 64.137 s to the last progress record.
* [Extension](markwire_extension.py) checked padding and a final unsampled exchange on 11,050 pairs through eight events. With private unmarked sends the one-token scalar decoder passed 50,950 local tests over 275 history cases and the endpoint of the specific code collided on all 4,095 adjacent pairs through twelve. Here the errors are 0.999999 times the common critical radius, all sign patterns through three and four patterns later for the positive tests. The repeated-symbol decoder passed 43,004 evaluations, 19,440 per scalar mode and 4,124 for silent two-digit messages. These use 0.999 times the eventwise bound. The 4,420 history and mode combinations include reuse of openings and all ordered binary exchanges through four on four sites, plus ternary and quaternary cases. Every pair of unequal words in each of these three alphabets through six events has an explicit common context, 19,509 constructions. All three tables matched on reversal (56.301 and 56.380 s).
* During development, a four-symbol unit check found two function arguments reversed in the multi-digit test. That exact case is now a regression test. A first full extension attempt stopped before any tables on a generator length check. Materializing the same deck in either order fixed it. All twelve tests passed. These figures count overlapping checks, never independent trials. The error endpoints concern the given codes, not every possible continuous protocol.

See `metrics/pairwire_mark_*.csv`. A new destination can be populated with `--write` on the two drivers. On an existing destination the drivers require byte agreement. No fitting or paid resources.
