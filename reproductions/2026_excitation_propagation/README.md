# Excitation propagation branching and pairing

Figure 3 measures one-step Heisenberg propagation through a double excitation. A controlled-excitation string has disjoint factors. An excitation flips the occupations of its orbitals when they match one orientation of its split. A control selects occupations that fill one side and empty the other. The weight counts orbitals and the length counts factors. [Schultheis and Kaldenbach, arXiv:2612.19244v1, §4.1 and Fig. 3](https://arxiv.org/html/2612.19244v1#S4.SS1)

## Sampling and counting

For each of the four transition panels, we draw 200,000 strings on 100 modes and test each against the same 300 independently sampled antisymmetric double excitations. Each gate uses four uniformly chosen distinct modes. We bin by input weight or length, count each nonzero sine and cosine branch in Eq. (18) separately, and count one no-branching event when both vanish. We exclude the explicit input term on the right-hand side of Eq. (18). Disjoint factors carry through unchanged.

The primary input weight or length is uniform from 1 through 100. The weight panels sample the secondary weight uniformly from zero through the remaining capacity as stated in §4.1, then sample each nonzero weight's factor count uniformly from 1 through that weight. The length panels sample the secondary length uniformly from zero through the remaining capacity, then draw primary and secondary excess weights uniformly in sequence from the available modes, skipping the second draw if there are no secondary factors. For each class we give every factor one mode and assign excess modes to uniformly chosen factors. Each mode independently chooses a side. We choose each factor's symmetry with equal probability, except that a single-mode input control is the nontrivial antisymmetric form $Z_i$ up to sign. Section 4.1 does not specify the factor-size and symmetry distributions for the transition panels, or the other length and weight draws given the primary length.

In the branch counts, a symmetric single-mode control is the scalar identity and contributes zero weight and length. The original reproduction counted such generated factors as one mode and one factor. We checked the corrections to both branches against exact Fock-basis commutators and double commutators on 12,000 randomly generated eight-mode examples. The check found 1,352 structural differences before the correction and zero afterward, with agreement on whether the commutator vanishes in every case. The public companion code keeps nonempty formal factors at the point where it emits branches. The arXiv source and the public companion repository provide no Figure 3 sampler or raw counts with which to settle the figure's counting convention. [Appendix G.2](https://arxiv.org/html/2612.19244v1#A7.SS2) · [Companion implementation](https://github.com/dlr-wf/ExcitationPropagation/blob/24f79bac660269a306e8c652d488b195b46a5648/src/basis/ternary/propagation_core.rs#L16-L43)

For the pairing panel, each control string is tested against the same 300 random occupation states, following §4.1. For any occupation pattern, the random sides of a weight-$w$ control match it up to reversal with probability $2^{1-w}$. The factors are disjoint, so their probabilities multiply to $2^{L-W}$. The integer archive contains increase, decrease, unchanged, and no-branching counts for each transition bin, plus paired and attempted trials per pairing bin.

## Comparison with Figure 3

Growth and shrinkage cross at input weights 51 and 56 for excitations and controls. Shrinkage dominates through most of the upper range of both length panels. In the control-length panel, no branching overtakes shrinkage at length 93 in the corrected run. At length 99 shrinkage falls to 9.41%, while the published curve gives 99.59%. The pairing curve follows $2^{L-W}$, with a maximum absolute discrepancy of 0.0036 over $W-L=0,\ldots,12$. The transition probabilities differ substantially, so the result is **partial**. The paper values below are read from the original vector figure. [Figure 3 SVG](https://arxiv.org/html/2612.19244v1/op_flow_unreduced_combined_5panel_sharey_log_paper.svg)

| Observable | Original TenCirLab | Corrected TenCirLab | Paper |
| --- | ---: | ---: | ---: |
| No branch, $G$-weight 1 | 17.33% | 17.33% | 1.95% |
| No branch, $C$-weight 1 | 13.95% | 13.95% | 1.80% |
| Unchanged, $G$-length 60 | 8.72% | 8.72% | 0.031% |
| Unchanged, $C$-length 60 | 9.18% | 9.17% | 0.037% |
| No branch, $C$-length 99 | 90.59% | 90.59% | 0.414% |

### Two constraints on the reported no-branch rates

At primary weight 1, the paper samples the secondary weight $w$ uniformly from 0 through 99. For uniformly placed supports and a gate on four distinct modes, the disjoint fraction is $\sum_{w=0}^{99}\binom{99-w}{4}/[100\binom{100}{4}]=0.192$. Disjoint gates commute with the string. A fraction $q$ of commuting trials contributes at least $q/(2-q)$ of counted events because every other trial yields at most two new terms. Disjoint trials alone therefore imply a no-branch rate of at least 10.62%. This bound does not depend on factor sizes, sides, symmetries or the treatment of newly generated scalar factors.

At $C$-length 99, at least 98 of the modes are single-mode $Z_i$ controls. A gate acting on four of them preserves their product because it flips four occupations. This gives $q\geq\binom{98}{4}/\binom{100}{4}=92.12\%$ and a no-branch rate of at least 85.39%. The bound holds for any allowed allocation of the remaining two modes, given the nonidentity control convention of Appendix G.2.

The published values at these bins are incompatible with the respective assumptions and the no-branch denominator of §4.1. Drawing a fresh bank of gates for each string in separate 25,000-string checks gave 17.70% and 14.50% at primary weight 1 and 90.60% at $C$-length 99. The results leave open whether the published simulation sampled different gate/string pairs, used a different operator or counting convention, or had a counting error.

### Sensitivity of the length-60 discrepancy

At input length 60, the probability of an unchanged branch depends strongly on how the 100 modes are allocated. The checks below draw fresh gates per string. In each variant, `secondary` is the number of factors of the other type and `remaining = 100 - 60 - secondary` is the number of modes left after assigning one to each factor. Excess modes assigned to a class are distributed among its factors as in the default sampler.

| Allocation | Unchanged $G$-length | Unchanged $C$-length |
| --- | ---: | ---: |
| Default sequential draws | 8.80% | 9.15% |
| Zero primary excess, original secondary excess draw | 16.16% | 16.13% |
| Draw the secondary length, assign all remaining modes to primary factors | 4.38% | 4.55% |
| Zero secondary length, assign all 100 modes to primary factors | 0.0079% | 0.0065% |

With full primary support every gate hits primary factors, so it rarely leaves their length unchanged. The unspecified allocation can thus account for an effect this large at length 60. Which allocation generated the paper's curves remains unknown, and even the full-primary choice cannot resolve the bound at $C$-length 99.

#### Replay the fresh-gate checks

1. Use `_sample_string` in `main.py` with `modes=100` and the `primary` draw replaced by the bin being checked. Use panels 0 and 1 at weight 1, panels 2 and 3 at length 60, and panel 3 at length 99. For the three additional length-60 variants, replace the excess pair `[first, second]` with `[0, second]`, `[remaining, 0]`, or `[remaining, 0]` with `secondary=0`, respectively. In the first variant, keep the original `first` draw when computing `second`'s upper limit.
2. For each panel, bin and allocation, start a fresh `numpy.random.default_rng(290)`. For each batch `k = 0, ..., 99`, build 250 strings by mapping the sampler over `jax.random.split(jax.random.key(k), 250)`. Draw candidates with `rng.integers(0, 100, (250, 320, 4), dtype=numpy.int32)`. Each string has its own 320 candidates. Discard any candidate with a repeated mode and keep all the others, about 301 gates per string on average.
3. Evaluate `excitation_branch_deltas` with `gate_sides=[1, 1, -1, -1]` and `gate_minus=True` for each retained candidate. Count the signs of the two deltas in the selected panel for active trials and count one no-branch event per inactive trial. Sum counts over the 100 batches and divide each category by the total count.
