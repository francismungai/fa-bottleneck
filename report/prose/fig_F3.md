Measured (T3): the final gradient cosine with BP (M1) per hidden layer, for each width. Three patterns stand
out. (1) The bottleneck layer itself (layer 3) is the best-aligned layer at most widths, 0.8-0.92 for k = 8-32
for both rules and datasets. (2) In layers 1-2, before the bottleneck, FA's alignment stays roughly constant
as k shrinks (about 0.43-0.68), while DFA's falls from 0.65-0.81 at k = 256 to 0.20-0.29 at k = 2; at k = 256
DFA is the better-aligned rule there, at k <= 4 FA is. (3) In layer 4, after the bottleneck, alignment falls as
k shrinks for both rules and becomes negative for FA at k <= 4 on MNIST (-0.16, -0.14) and at k = 2 on
Fashion-MNIST (-0.29). The negative values were confirmed by an independent recomputation from saved
checkpoints (section 7). Interpretation: the failure is not located only at the narrow layer; DFA loses
alignment upstream of it, and both rules lose it downstream.
