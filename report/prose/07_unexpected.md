Measured results that did not fit the hypotheses or the expected picture, most important first. Each
paragraph separates the measurement from the interpretation.

**1. DFA, not FA, loses alignment before the bottleneck (H2 refuted in the opposite direction).** The project's
own prediction was that FA, whose error signal must pass backward through the narrow layer, would lose more
alignment in layers 1-2 than DFA, which sends the error to every layer directly. The opposite was measured: at
k <= 16, layer 1-2 alignment is higher for FA than DFA by 0.13 (MNIST) and 0.12 (Fashion-MNIST), intervals
0.10-0.16 and 0.08-0.17 (T11). The reversal is driven by the narrowest widths: at k = 256 DFA is the better
aligned rule in layers 1-2 (0.65-0.81 vs 0.45-0.61), but its alignment there falls to 0.20-0.29 at k = 2 while
FA's stays at 0.50-0.63 (T3, F3). DFA's accuracy collapses at the same point (MNIST k = 2: 84.22 % vs FA
90.35 %, T1). Interpretation (not tested): DFA's layer-1-2 updates must anticipate how the network above,
including a 2-4-unit layer, maps them to the output; FA's signal is shaped by the actual chain of feedback
matrices through the narrow layer, which may be easier to align with when that chain is very low-rank.

**2. Negative alignment directly after the bottleneck.** In FA at k <= 4 on MNIST and k = 2 on Fashion-MNIST,
the final gradient cosine of hidden layer 4 (the 256-unit layer after the bottleneck) is negative (-0.16,
-0.14, -0.29; T3), with per-seed values from -0.65 to +0.14. F4 shows it turning negative early in training
and staying there. This was checked independently: for saved checkpoints the cosine was recomputed with
automatic differentiation for BP and hand-written FA/DFA error signals, outside the project code, and all
values matched the logged ones to four decimals, including -0.648. The forward-backward weight alignment of
that layer (M4) stays low for FA (about 0.1-0.2, drifting toward zero on Fashion-MNIST) while DFA's grows.
Interpretation (not tested): with a 2-4-unit input, layer 4's activity can only change through the
bottleneck, which FA trains through a different feedback matrix, so layer 4 never moves in the direction its
own feedback assumes.

**3. The same rule for the last hidden layer, opposite outcomes.** For the last hidden layer, FA and DFA both
send the output error through one fixed random matrix, yet in the depth tier FA is best aligned there (0.48-
0.80) and DFA worst (0.09 for Fashion-MNIST L = 8, 0.00 for MNIST L = 12; T6, F7). On MNIST at L = 12, DFA's
alignment drops to about 0.2-0.35 in every layer (from 0.54-0.68 at L = 4-8), but its accuracy gap to BP is
only 1.46 points, half of FA's 3.00 (T5). Interpretation: whether a layer aligns depends on how the weights
above it evolve, which is set by the rest of the network, not only by the layer's own rule; and gradient
cosine and accuracy can disagree, as Hao et al. (2026) warn.

**4. The narrow layer is the best-aligned layer.** Across widths 8-32 the bottleneck layer has the highest
final cosine of all layers, 0.81-0.92 for both rules (T3, F3), and in F4 it aligns first. The failure at small
k therefore shows up around the narrow layer (before it for DFA, after it for both), not in it.

**5. Random feedback trains autoencoders much worse than classifiers.** FA and DFA reconstruct worse than PCA
at every width on both datasets (T7), although BP beats PCA up to k = 64. DFA is also worse than the best
network with untrained hidden layers (the least-squares optimum of the Frozen decoder) at k = 4-32 on MNIST and
k = 8-64 on Fashion-MNIST (T7, S4). At k = 2 the FA, DFA and Frozen reconstructions are close to the same
blurred average for every input (F9).

**6. ReLU makes random feedback worse, and DFA with ReLU fails at k = 4.** With ReLU (ablation 4b), FA's gap to
BP is larger than with tanh at every width (MNIST k = 256: 1.86 vs 1.08; k = 32: 2.52 vs 1.33; k = 4: 5.08 vs
1.67 points; T8 against T1), and so is DFA's at k = 256 and 32. DFA with ReLU at k = 4 reaches only 52.97 +/-
12.01 % (gap 44.06 points). Its learning-rate pilots get worse at every higher rate (63.8 % at 3e-05 down to
9.9 % at 0.01; T9): it fails at every rate tried. (Four DFA ReLU pilots diverged, but at k = 256 and 32, at
rates of 0.01-0.3 that were not chosen.) Three seeds, so the size is
uncertain; the failure is not.

**7. Adam narrows FA's gap at k = 4 but not DFA's.** With Adam (4c), FA's gap at k = 4 is 0.91 points
(interval 0.04-1.78) against 1.67 with SGD in Tier 1; DFA's is 4.63 (2.26-7.00) against 5.00 (T8, T1). Three
seeds and a different selection grid, so this is a pointer for future work, not a finding.

**8. A bottleneck at the first layer hurts BP itself.** With k = 8 at hidden layer 1 (4d), BP reaches only
92.73 % (97.71-98.01 % at positions 2-4), and the FA and DFA gaps there have intervals that include zero
(T8). At positions 2-4 the gaps are similar (1.49-2.22 points). Position therefore matters mostly through what
it does to BP.

**9. Things that failed or had to be redone.** No run failed. Five learning-rate pilots diverged, all in the
ReLU ablation (T9, T10). In 30 of 220 configurations the first learning-rate search ended at the edge of the
tried range; a wider search (release v1.1) changed the rate for 12 of them and left every Tier 1-2 result and
every verdict unchanged (section 8). For the Frozen autoencoders SGD did not converge in 30 epochs even at rate
30, so their least-squares optimum was added as a reference (D-35). The checkpoint zips of slot w3 could not be
downloaded through the Colab command line and remain on the lead's Google Drive.
