# PAIRWIRE | Finite outputs and bystander coding

30 December 2026 UTC. The earlier [local-symbol result](PAIRWIRE_PROOF.md) allowed all messages from a real interval. Its grid calculation counted attainable single-coordinate packings. Here the grid can be the actual communication alphabet. This also permits examples where strict separation at zero noise still matters.

## Contract

Use fixed marker weights r ≥ 1 and denominator D=2r+n−2. The two transmission alphabets P and U are nonempty finite subsets of [0,1] for marked and unmarked senders. At each of d public broadcasts a sender remembers its original symbol and mark. Each learns only its own inputs, agreed constants and the common received history. Error is bounded by e in absolute value. Every participant must restore its own new symbol. In the known case there are q symbols with given positive multiplicities, all placements are admitted, and the rules and starting states are identical for sites with the same local information. In the unknown case all assignments from an alphabet of q symbols are admitted.

Consider the following one-dimensional effective alphabets.

* With known totals, V contains every r p − u for p in P, u in U.
* Without, V contains every r p for p in P.

Define b by a left-to-right scan. Take the least remaining point z and remove the whole closed interval [z,z+2De]. Repeat until nothing remains. The number of steps b is both the maximum number of points separated by strictly more than 2De and the minimum number of sets covering V with each set of diameter at most 2De. Indeed the selected points and the removed sets witness both inequalities. This elementary order property is not a new packing theorem.

**Exact criterion.** Recovery is possible exactly when q ≤ b^d, subject to q ≤ n for the known inventory. Feedback within the exchange does not enlarge this range. The statement includes e=0.

## Justification

Use d digits in base b, mapping digits to the chosen points of V. Keep one specific representing pair (p,u) for each digit in the known case. Each site uses the codeword of its symbol, sending p if marked and u otherwise. In coordinate t the background total Tₜ is the sum of u over the inventory, with multiplicities. It is known even though neither of the marked symbols is public. The numerator is Tₜ plus the two selected effective digits. A marked receiver removes Tₜ and its own contribution. Nearest-point decoding gives the partner digit. In the unknown case all unmarked sites send one fixed element of U. Subtract their constant contribution (n−2)u and the receiver's own digit instead. Consecutive digits are separated at the stated disturbance level. If b=1 the only admissible case has one symbol.

For necessity without totals, vary just the other marked symbol. Its possible clean contributions, up to a common shift, are contained in V. Each scan group fits one error ball in numerator units. Keeping a largest group under a common corrupted symbol leaves at least a fraction 1/b of the candidate partners after each transmission, even for interactive rules. If a multiplicity repeats in the known inventory choose that symbol for the receiver. The partner can take any of the q symbols. After any common prefix define pₓ,uₓ as the two current sends of original symbol x with or without marks. They are well defined by anonymity, up to arbitrary unused values for impossible roles. All worlds use one Tₜ and the same effective digit of the receiver. The scan bound again applies.

In the all-distinct known case b=1 leaves at least two indistinguishable partners since n ≥ 4. If b ≥ 2 and q > b^d, before any broadcasts at least b^(d−1)+1 symbols belong to one scan group of the first effective contributions. Select this many. Choose a receiver symbol outside the selection. One exists because b^d+1 ≥ b^(d−1)+2. The first common received value can hide all these partners. In the remaining d−1 transmissions use the same repeated-group argument with that fixed receiver. At least two possibilities survive. This step is why simply fixing a receiver before counting q−1 partners gives a weaker bound.

## Binary messages

For P=U={0,1} the known-inventory alphabet consists of −1, 0, r−1 and r, with coincidences removed. At r=2 all four values have unit spacing. With four sites and distinct symbols a single shared scalar can therefore exchange a four-symbol alphabet using one bit per site at every e strictly below 1/12. Here D=6. In increasing digit order choose (p,u)=(0,1),(0,0),(1,1),(1,0). The constant background is 2. At equality only two symbols fit a single broadcast as two adjacent points cannot both be selected. Without an inventory at most two fit even at zero noise.

For an equally spaced grid of m levels and r=m, the effective values multiplied by m−1 fill every integer from −(m−1) through m(m−1) exactly once. Successive marked levels give adjacent blocks of m integers. Thus b=m² if 2De < 1/(m−1). There is a cost in resolution at the receiver. For arbitrary noise set s=floor(2De(m−1))+1. Taking every s-th point gives b=1+floor((m²−1)/s). The result concerns fixed totals, local outputs and an assigned set of two senders receiving marks privately. It is not a rate for arbitrary source vectors or a multiple of the physical capacity of a wireless link.

## Optimizing the rule for the full product alphabet

Fix a = |P| ≥ 2 and b₀ = |U| ≥ 2. Assume n ≥ a b₀ if all digits are to occur in one known inventory. Require a b₀ distinct effective digits. We may choose the two grids and r ≥ 1. The **largest possible minimum distance in received units** is

    1 / (2b₀(a−1)+(n−2)(b₀−1)).

The corresponding error supremum is half that value and the endpoint is impossible. Use uniform grids and choose r=b₀(a−1)/(b₀−1). For n>4 the two grids and weight at the optimum are unique as ordered sets, up to relabeling.

Indeed all a b₀ contributions lie in an interval of length r+1. And at fixed p the b₀ possible bystander contributions lie in an interval of length one. Their minimum spacing divided by D is at most

    min{(r+1)/(a b₀−1), 1/(b₀−1)} / (2r+n−2).

The first ratio with the denominator included is nondecreasing, strictly increasing for n>4. The second is strictly decreasing. The intersection is the claimed r. The uniform construction makes the a blocks adjacent and internally equispaced, giving equality. When n>4 both bounds must be tight at the optimum. Tightness forces U to fill the unit interval at uniform spacings and all contributions to fill the whole range in equal steps. The ordered contributions for each p are then consecutive in this full grid. They cannot overlap, and there can be no missing positions. The starting indices of successive blocks are therefore separated by b₀ steps. The extreme points force P to start at zero and end at one. This gives the stated uniform P. No uniqueness conclusion is needed for n=4.


## Related constructions and checks

The use of adjacent blocks in an amplitude alphabet predates this calculation. See e.g. [Dong et al., 2016](https://doi.org/10.1109/JSTSP.2016.2607684) on uniquely decomposable constellations. The application here uses a hidden normalized denominator, a conserved inventory and knowledge of one's own local symbol. No claim of priority is made for mixed-radix coding or the interval scan.

[Implementation](pairwire_alphabet.py). In the first table the integer label after P or U lists levels in units of 1/6. For each of the [200 choices](metrics/pairwire_alphabet_001.csv) of two alphabets, multiplier and inventory convention, the code tests zero and both sides of every change in the permitted distances (each positive distance and one quarter of a grid unit below). All 2,246 configurations agreed with a separate search over 3,960,762 nonempty subsets. Every one of 46,480 extremal received values decoded correctly in its own construction. This counts computations, including repeated cases.

The [second table](metrics/pairwire_design_001.csv) varies both alphabet sizes over {2,3,4,7}, with n=max(5,a b₀). It examines all subsets of those sizes on the seven-point grid, all weights 1, 4/3, …, 8 and the predicted optimum if missing. Of 188,280 designs, one per shape attained the continuous bound. These arithmetic tests came after the proofs. Both orders returned identical tables (2.8011 and 3.4606 seconds locally).

    python -I -B pairwire_alphabet.py
    python -I -B pairwire_alphabet.py --reverse

The verification uses the Python standard library and the existing public tables. It performs no learning, network requests or file changes.
