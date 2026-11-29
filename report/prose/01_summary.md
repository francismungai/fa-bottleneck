**Question.** Feedback alignment (FA) and direct feedback alignment (DFA) train neural networks without
sending the forward weights backward, which makes them candidates for how a brain could learn. Both are known
to struggle when a layer is very narrow or the network is deep. This study asks where exactly they break, how
FA and DFA differ, and whether a narrow layer hurts them because it carries too little information or because
it has too few weights to align with the random feedback.

**Method.** Fully connected tanh networks were trained on MNIST and Fashion-MNIST with backpropagation (BP),
FA, DFA and a Frozen baseline (only the output layer learns), under identical conditions: the same seeds and
batches, 30 epochs of SGD with momentum, and a learning rate chosen separately for every configuration on
validation data. One hidden layer was narrowed from 256 to 2 units (5 seeds), depth was varied from 2 to 12
hidden layers (5 seeds), autoencoders were trained with codes of 256 to 2 units (3 seeds), and four ablations
were run on MNIST, including one that keeps the layer at 256 units but lets only m of them learn (8 seeds).
During training the agreement of each rule's update with BP's gradient was measured layer by layer, and five
hypotheses fixed before any run were judged by paired 95% intervals over seeds. All 1,876 runs completed;
five learning-rate trial runs diverged and none failed (T10).

**Main findings.**
1. **The gap to BP stays small until the layer is 4-8 units wide, then rises steeply.** On MNIST, FA's gap
   grows from 1.08 points at k = 256 to 1.50 at k = 8 and 6.15 at k = 2; DFA's from 0.78 to 1.74 and 12.28. On
   Fashion-MNIST both reach about 6.7 points at k = 2 (T1). The gap first exceeds 2 points at k = 4, except FA
   on MNIST at k = 2 (T2). H1 (the FA gap grows as k shrinks) is supported: 0.42 points (0.10 to 0.74) on MNIST
   and 0.50 (0.14 to 0.86) on Fashion-MNIST from k = 256 to k = 8 (T11).
2. **DFA, not FA, loses alignment before the bottleneck.** This study predicted the opposite (H2), which is
   refuted: at k <= 16, layer 1-2 alignment is higher for FA by 0.13 (0.10 to 0.16) on MNIST and 0.12 (0.08 to
   0.17) on Fashion-MNIST (T11). DFA's accuracy collapses at the same widths (MNIST k = 2: 84.22 % against FA's
   90.35 %, T1).
3. **Depth erodes early-layer alignment but costs little accuracy.** Layer-1 alignment at 12 hidden layers is
   0.15-0.53 lower than at 2 for both rules on both datasets (H3 supported, T11), yet at 12 layers the gap to
   BP is only 3.00 and 2.84 points for FA and 1.46 and 0.64 for DFA (MNIST, Fashion-MNIST; T5).
4. **In classifiers, random feedback is far better than untrained hidden layers; in autoencoders it is not.**
   Accuracy minus Frozen is 48-69 points at k = 2 and 5.8-9.6 at 12 layers, so H4 is refuted (T11). But FA
   and DFA autoencoders reconstruct worse than PCA at every code width, and DFA is worse even than the best
   possible Frozen autoencoder at k = 4-32 (MNIST) and 8-64 (Fashion-MNIST) (T7, S4).
5. **The evidence points to lost information flow, not too few weights to align.** Letting only 4 of 256
   units learn changed the gap to BP by +0.04 points (-0.15 to 0.22) for FA and -0.03 (-0.23 to 0.17) for DFA,
   so H5 is inconclusive and any effect is at most about 0.2 points; physically narrowing the layer to 4 units
   raised the gaps to 1.67 and 5.00 points (T8, T11, T1, F10). This holds for MNIST, tanh and 256-unit
   layers; other settings were not tested.
