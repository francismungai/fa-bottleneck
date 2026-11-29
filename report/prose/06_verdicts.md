One interpretation per hypothesis; statistics, intervals (paired 95% t-intervals over seeds) and verdicts are
from T11 above.

- **H1, supported.** FA's gap to BP at k = 8 minus its gap at k = 256 is 0.42 points (0.10 to 0.74) on MNIST
  and 0.50 (0.14 to 0.86) on Fashion-MNIST. Interpretation: the gap does grow as the layer narrows, but the
  k = 8 test catches only the start of it; most of the growth comes below k = 8 (MNIST FA: 1.08 at k = 256,
  1.50 at k = 8, 6.15 at k = 2; T1).
- **H2, refuted.** In layers 1-2 at k <= 16, FA's final gradient cosine is higher than DFA's, not lower: by
  0.13 (0.10 to 0.16) on MNIST and 0.12 (0.08 to 0.17) on Fashion-MNIST. Interpretation: DFA, not FA, loses
  alignment before the bottleneck, mainly at k = 2-4, where DFA's accuracy also collapses (section 7,
  item 1).
- **H3, supported.** Layer-1 gradient cosine at 12 hidden layers minus at 2 is -0.25 (-0.30 to -0.20) for FA
  and -0.53 (-0.63 to -0.43) for DFA on MNIST, and -0.39 (-0.44 to -0.34) and -0.15 (-0.17 to -0.13) on
  Fashion-MNIST. Interpretation: early-layer alignment fades with depth for both rules, but the accuracy cost
  is modest (at 12 layers the gap to BP is 0.64-3.00 points, T5), so a falling cosine does not translate
  one-to-one into lost accuracy.
- **H4, refuted.** Test accuracy minus Frozen is 48.2-68.6 points at k = 2 (lowest interval bound 38.7) and
  5.8-9.6 points at 12 layers (lowest bound 5.4), far above the 2-point threshold in every cell.
  Interpretation: in classifiers, even at the worst width and depth tested, random feedback trains the hidden
  layers into something much more useful than random features; at k = 2 part of the margin is because a
  random 2-unit layer destroys most of the input (Frozen reaches 21.72 % on MNIST, T1). In autoencoders, which
  H4 does not cover, the picture differs: DFA does worse than the best possible Frozen network at several
  widths (T7, S4; section 7, item 5).
- **H5, inconclusive.** The gap to masked BP at m = 4 minus at m = 256 is +0.04 points (-0.15 to 0.22) for FA
  and -0.03 (-0.23 to 0.17) for DFA, with eight seeds. Interpretation: no growth of the gap was detected, and
  the intervals exclude an increase larger than about 0.2 points, which is small next to the effect of
  physically narrowing the layer to four units (FA gap 1.67, DFA 5.00, against 1.08 and 0.78 at k = 256; T1,
  F10); for RQ5 this points to lost information flow, not too few weights to align, as the main cause under
  these conditions. The five extra seeds were added after the three-seed result was seen (section 8); they
  did not change the verdict and moved both means toward zero.
