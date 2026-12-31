# TILTPRISM | Box selection with three, four and five letters

31 December 2026 UTC. [Protocol](TILTPRISM.md) at f0a7d639e0df661f65dbd06a9d61fe0779a60fd9. The [mathematical argument](TILTPRISM_PROOF.md) gives the eventual exact optimum at fixed alphabet q≥3, without an explicit onset. These finite computations can falsify particular extensions of a claim. They cannot certify every cost array in a finite dimension.

## Extremum and loss of a shortcut

A box assigns cost zero to b_i of the q letters at site i and one to each remaining letter. Its strict count is its volume B=∏ b_i. Under an upper bound M on that count, compare optimized entropy exponentials from all boxes. The feasible box with the most words need not give the largest value.

At q=3, n=6 and M=32, taking three full sites and three singleton sites gives volume 27 and value 364.5. The only pattern of volume 32 uses five two-letter sites and one singleton. It gives less than 343.12. These are the candidates, not entropy values for actual laws at the limiting tie. Section 7.1 of the proof gives a separate example at arbitrarily large deficits for every fixed q≥3. It shows that maximizing volume alone can cost a fixed proportion, even as the volumes approach each other in ratio.

For 3≤n≤34, use every feasible **exact** box size with d=n−floor(log_q B)≥3 as the cap M. Each site-count histogram is counted once before taking the best at that size. Then compare that best with all smaller alternatives.

| q | Histograms | Caps | Smaller beats every exact box | Best exact wins |
|---:|---:|---:|---:|---:|
| 3 | 7,443 | 7,443 | 3,557 | 3,886 |
| 4 | 72,666 | 14,072 | 6,580 | 7,492 |
| 5 | 572,039 | 136,628 | 118,978 | 17,650 |

All 528 tested powers of q per alphabet gave the equal-size optimum, in agreement with the [earlier power theorem](TILTRANK_PROOF.md). At fixed volume, replacing two factors of two by factors one and four improved the score in every applicable test, 58,594 comparisons for q=4 and 435,411 for q=5. This last claim concerns the immediate effect of one such replacement, not the optimality of all fully compressed histograms. No interval overlaps or ties remained in the indicated comparisons.

For q=3, an [additional comparison](metrics/tiltcut_prism_extended_001.csv) across 595 distinct (n,M) combinations used deficits up to 256 and logarithmic count indices up to 128. In 530 cases the best feasible box had an interval strictly above that of the box made only of full and singleton sites with the largest permitted number of full sites. In the other 65 the winner was exactly that histogram.

## Challenge from non-box costs

For each listed alphabet, enumerate all multisets of sorted letter-cost vectors, each with minimum zero. The number of possible sites on mesh j/D is C(q−1+D,D). This list includes the all-zero site. Filter to d≥3 at the *actual* strict count of each example, compare its optimized value with the best box under that cap, and preserve all cases on both sides of the comparison.

| q | D | Lengths | Generated | Eligible | Same winning histogram | Strictly lower |
|---:|---:|---|---:|---:|---:|---:|
| 3 | 3 | 4–10 | 184,470 | 170,766 | 159 | 170,607 |
| 4 | 2 | 4–9 | 92,092 | 80,409 | 177 | 80,232 |
| 5 | 2 | 4–6 | 53,448 | 29,461 | 84 | 29,377 |

There were zero excesses and zero unresolved comparisons in 280,636 eligible arrays. The 420 agreements were actual box identities. The eligible arrays included 893 boxes, of which the other 473 lost to a box of the same or smaller size. Each example covers a histogram, not a random draw of a word.

## Reproduction

Run in the V2 directory with standard-library CPython 3.13.14 and assertions enabled.

    python -I -B test_tiltprism.py
    python -I -B tiltprism_check.py
    python -I -B tiltprism_check.py --reverse

[Eight controls](test_tiltprism.py) test direct enumeration, derivatives and interval containment with rational values, a genuine product just to one side of a count change, endpoints, the known power optimum and the envelope lookup. [The optimizer](tiltprism.py) uses dyadic endpoints at scale 2^72 and exact signs after multiplying by the positive denominators. The numerator of the objective before division by the power of the variable is nondecreasing in that variable. Combining its endpoint values with opposite bounds for the denominator gives an outward interval. The digital decisions use that interval before display rounding.

[The checker](tiltprism_check.py) traverses opposite orders in separate processes using independent composition generators and two strict counts. To form the running maximum over caps both passes must accumulate sizes in increasing order. They share the optimizer and bound code. Initial writing alone used --write. The two traversals took 489.49 and 462.48 seconds. All bytes matched on replay. Output was 21,323,400 bytes within the stated limit. Local CPU only, no additional paid work.

* Concatenate the [box tables](metrics/tiltcut_prism_boxes_001.csv) in lexicographic order by filename, reading each header once. Each histogram specifies how many sites have each number 1,...,q of free choices. The column size gives the volume of the winning box, terms the number of candidate shapes at the exact volume. The comparison smaller is above if a smaller volume wins. The comp columns refer to the volume-preserving operation.
* The [cost table](metrics/tiltcut_prism_costs_001.csv) groups by actual count. Its total is the number of histograms, boxes the number already on the box mesh, and identity the ones equal to the winner. The digest is of sorted tuples of site histogram, box bit, class and displayed endpoints. The site types use lexicographic order on the multiplicities of the costs at that site.
* All stored objective endpoints are in units of 10^−10 after division by q^r where r=floor(log_q M). In particular d in the tables uses the cap, even when the winning volume is smaller. Comparisons between displayed rounded endpoints need not resolve every question on their own.
