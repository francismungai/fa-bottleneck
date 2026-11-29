Measured (S2): validation accuracy per epoch for every Tier 1 configuration, mean over seeds. For k >= 8 all
trained methods reach their plateau within about 5-15 epochs and stay flat, so 30 epochs is long enough there.
At k = 4 and especially k = 2 the FA and DFA curves are noisier across seeds and still drifting upward at
epoch 30 on MNIST k = 2 (FA ends near 90 %, DFA near 83 %), so part of the gap at k = 2 may be slower learning
rather than a lower ceiling. Frozen is flat from the first epoch at every width. Interpretation: the fixed
30-epoch budget is adequate for the main comparisons but may overstate the k = 2 gaps; this is listed as a
limitation.
