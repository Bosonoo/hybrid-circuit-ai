# PAIRWIRE | Zero-error exchange on a shared current

[Protocol and claims](PAIRWIRE.md). These statements concern an idealized communication constraint. For the connection to an earlier recurrent model see [the local update](flyswap_cell.py). That implementation has extra restrictions and no explicit coding stage.

## 1. Contract

A fixed population of n ≥ 4 sites holds one record per site. At a trade exactly two sites see a local mark. They must exchange their previous records. All other records stay put. An ineffective trade can be indicated by a shared flag and requires no change. In each of d ≥ 1 successive scalar broadcasts each site sends a number in [0,1]. The public value is

    y = (r × sum of marked messages + sum of all unmarked messages)/D + noise,
    D = 2r+n−2,   r ≥ 1,   |noise| ≤ e.

The same y reaches every site. Noise can depend on everything already computed and on current messages. There is no random-error model. Values outside [0,1] after corruption are allowed. Clipping these received values does not change the fixed-weight results. In particular a common midpoint lies in the original interval.

Sites can remember their own records, local history, previous received values, public constants and current flag. They cannot learn other markers, use a second channel or read out the winner of a comparison between sites. The communication schedule is fixed and visible. No hidden information passes in start time, stopping time, or event duration. An opening record is held locally. For the first result, identical initial content at a given site means identical local state across worlds. A public initializer common to all worlds is allowed.

## 2. A sharp bound with only one active record

Require exactly one site to have the highest local score, identifying the unique holder of a one. This requirement does not force any site to be able to determine whether it wins. The **sharp condition** for all histories is

    2 D e < r+1.

Necessity. Start two worlds with the one at A and B respectively. Trade A with C, then B with F, where all four names are distinct. In every broadcast under the first trade A is marked and B unmarked. Under the second their roles reverse. As long as the received transcripts coincide, only A and B can have different local states across the two worlds. Consequently the noiseless means differ by at most (r+1)/D at each broadcast. At the indicated failure level the adversary sends their midpoint to both. Induction sustains this until the end. In one world C must outrank F, in the other F must outrank C. The two corresponding scores are each identical across worlds. This is impossible. The argument permits position-specific rules, adaptive memory, any fixed number of broadcasts and arbitrary computation between them. A shared deterministic filter driven only by received means can be included in the transcript. One passage from a previous holder to another would not by itself prove a rank contradiction.

Sufficiency. Write b for a site's bit and m for its mark. Each site sends b exclusive-or m. If the holder is marked the clean numerator is r. Otherwise it is 2r+1. Separate at (3r+1)/2 in numerator units. In the first case flip the two marked bits. In the second case do nothing. This restores the exact local representation after one broadcast. Subsequent values of y are irrelevant on this trade. Apply induction to any sequence. When using continuous functions one may interpolate the decision across the positive gap between feasible received intervals. This construction supplies an arithmetic operation. It is an existence witness, not learned behavior.

For r=1 the radius supremum equals 1/n. A fixed radius e below 1/4 can be maintained at larger n by increasing r at least as fast as required by (1−4e)r > 2e(n−2)−1. In a softmax with two fixed logit levels the gap is log r. Holding r fixed while increasing n loses every fixed positive radius.

## 3. Local symbols, with or without a known inventory

Now require each site to recover its own new symbol after each event. With a known inventory, all q different labels occur and the number of each is common knowledge. Every placement is possible. Use identical initial states and local protocols at sites of the same type, with no distinguishing site addresses. With unknown inventory all assignments of a q-letter alphabet are possible, including repeated symbols, and initial states cannot reveal the other symbols. Sites do not exchange preprocessing messages.

For e > 0 let L=(r+1)/D in the known case and L=r/D in the unknown case. The exact criterion is

    q ≤ K^d,     K = ceil(L/(2e)).

K counts points with required separation **strictly greater** than 2e in a closed interval of length L. If K=1, only one symbol is possible. At e=0 an arbitrarily large finite alphabet fits the noiseless channel, subject to the inventory requirement q ≤ n in the known case.

Construction. Give the labels distinct d-digit codes over 0,...,K−1. Send the digits scaled to [0,1] by division by K−1, with constant zero if K=1. Work in each coordinate separately. A participant sends its digit x in these scaled units. A nonparticipant sends 1−x for known inventory and zero otherwise. When the digit total T is known, the numerator is

    (n−2)−T + (r+1)(x_a+x_b).

With arbitrary inventory it is r(x_a+x_b). Each marked site can remove the constant and its own contribution. Consecutive clean values for its partner are L/(K−1) apart in received units, strictly greater than 2e. Nearest feasible digit is unambiguous. Decoding all coordinates completes the exchange. The inventory is conserved. This scheme works without feedback from previous broadcasts.

Converse with unknown inventory. Fix the two participating sites. Let one of them vary over all q labels keeping every other symbol fixed. The other participant must distinguish them. After any common prefix of the received transcript, the clean values have range at most L. Partition that range into K intervals of length at most 2e, choosing a consistent convention at shared endpoints. All hypotheses in one part can have exactly the same received value. Keep the largest part. Iterating d times would leave multiple symbols indistinguishable if q > K^d.

Converse with known inventory. If one label repeats, take it as the fixed receiver. Let the partner vary and restore the inventory by exchanging its original record with the chosen one at a nonparticipating site. Equivalently, condition on the ordered pair of participating symbols. Given a common transcript, all sites with a given original symbol and marker send the same value. The numerator has a common background plus two contributions of the form u_x=r f_x−g_x, where f_x and g_x are marked and unmarked messages. Each contribution belongs to [−1,r]. Missing types can be assigned any value in range. The same interval argument applies because the receiver can face all q symbols.

The all-distinct case needs care. A fixed receiver has only q−1 possible partners. For K=1 it has at least two, which can be kept indistinguishable at every broadcast. For K≥2 suppose q > K^d. On the **first** broadcast partition the q values u_x / D into K parts as above. Find a part containing at least K^(d−1)+1 symbols. Choose exactly that many and take a receiver outside this selection. It exists because K^d+1 ≥ K^(d−1)+2. All selected partners can now yield a common first value for that receiver. The remaining d−1 broadcasts can separate at most K^(d−1) of them. The choice of the receiver after partitioning is valid because the sending rule sees only local identity, mark and prior common information. Giving the receiver's identity to the partner before it sends would change this converse.

## 4. Adaptive weights for one holder

Retain local recovery, the unique holder and homogeneous initialization. Each sender can choose its own weight in [1,R] from local content, local mark and prior received signals. The broadcast is the weighted sum divided by total weight, followed by noise. Only the normalized value is shared. The denominator itself is hidden. The sharp radius is half

    max_{1 ≤ b ≤ R} f(b),    f(b) = (R+2b)/(R+2b+n−3) − b/(R+b+n−2).

Compare two first exchanges involving the same marked empty receiver. In one case the other marked site holds the token, in the second an unmarked site does. The local categories in order are marked holder, unmarked holder, marked empty, unmarked empty. Their multiplicities are (1,0,1,n−2) and (0,1,2,n−3). Given common corrupted transcripts these remain valid categories of original local histories. For any four weights the maximum difference between the two means equals the total variation of the resulting four-category probability laws. An optimizing message takes value one on the positive differences, zero on the others. We can orient the difference toward the first law. The unique holder on the first side then sends one, the other sends zero. Increasing either holder weight to R cannot decrease the contrast.

Write b and c for the remaining two weights. The first law assigns less probability to the marked empty class and more to the unmarked empty class. Cross multiplication leaves positive factors R+(n−1)c and R+(n−1)b respectively. The gap is

    F(b,c) = (R+2b)/(R+2b+(n−3)c) − b/(R+b+(n−2)c).

For b ≥ c divide all weights by c and then raise both holder weights to R. This gives c=1 without loss. For b ≤ c the derivative in c is strictly negative. Indeed the denominator R+2b+(n−3)c is at most R+b+(n−2)c and (R+2b)(n−3)>b(n−2). Reduce c to b and use the previous case. Thus maximize f on the stated interval. Put k=R+n−2 and v=sqrt(2(n−3)/k). The derivative has the sign of v(k+b)−(k−1+2b). The maximizer is

    b* = min(R,max(1,(1+k(v−1))/(2−v))).

The interior value can also be computed without the maximizing b. Put t=n−3. At an interior maximum k+b*=(k+1)/(2−v) and k−1+2b*=v(k+b*). Since f(b)=k/(k+b)−t/(k−1+2b), its value there is (2k+t−2 sqrt(2kt))/(k+1). At R ≥ n−4 the lower endpoint b=1 always works, yielding (R+1)/(R+n−1). At the upper endpoint b=R the gain over fixed marker weight R is (R−1)(n−3)/((3R+n−3)(2R+n−2)). It is strictly positive when R>1.

At or above half the maximum contrast, a common midpoint can be enforced indefinitely within the exchange. Local restoration fails at the receiver. Below it one message using these weights and binary messages (1,0,0,1) distinguishes both cases. The shared decision to flip the two marked bits restores the invariant. This proof does **not** establish the adaptive-weight optimum for a maximum-score-only output. The necessity argument requires a receiver to recover its own record.

## 5. Boundaries of the argument

Independent stochastic channel errors, an observed denominator, player identities available as public metadata, a feed-forward controller receiving all marks, a cost measured after summing errors over time and a decoder using global access to every site's final representation can change the problem. Terminal ranking in Section 2 is the particular exception proved there. A failure of a trained transition below a supremum is compatible with all the bounds. Noise-free random tests cannot certify a positive worst-case radius.

## 6. Further results on the same channel

The additional [two-trade proof](PAIRWIRE_RANK.md) gives the same adaptive optimum as in Section 4 even for a unique highest score, assuming anonymous sites. A separate [identity-dependent result](PAIRWIRE_ORDER.md) treats agents assigned different deterministic schedules, with an exact minimum length near the largest tolerable noise for noninteractive local recovery. These extensions were derived after Sections 1–5.
