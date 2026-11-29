Measured (T4): the readout gap is BP's linear-readout test accuracy minus the method's, per layer, paired by
seed. For FA and DFA it is within about 2 points in every layer for k >= 8 (e.g. MNIST k = 8: FA 1.1-1.6, DFA
0.8-1.7), so the hidden representations they learn are nearly as linearly decodable as BP's. At k = 4 and 2
the gap appears in the bottleneck layer and the layer after it (k = 2, layer 3: FA 11.0 / 8.7, DFA 12.5 / 9.8
points, MNIST / Fashion-MNIST), while layers 1-2 stay within about 1-4 points. Frozen's readout gap is 4-7
points in layers 1-2 at every width and grows to 50-75 points in layers 3-4 at k = 2, because an untrained
narrow layer throws information away. Interpretation: at very small k, FA and DFA lose information at the
narrow layer that BP manages to keep (BP's layer-3 readout at k = 2 is still 92.6 % on MNIST), which is
consistent with the accuracy drop in F1. Because a linear probe on 2-4 units is limited even for BP, only the
gap, not the absolute readout, is interpreted at k <= 4.
