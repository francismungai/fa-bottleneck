- **Hinton (2022), random feedback is "particularly bad" with narrow bottlenecks.** Supported, with a
  qualification. In the classifiers, FA and DFA stay within about 1-2 points of BP down to k = 8, and the gap
  opens only at k = 4 and 2 (T1, T2; H1 supported). The remark holds for very narrow layers; for moderately
  narrow ones (16-64 units) we see little extra cost. In the autoencoders the cost is large at every width (T7).
- **Lansdell et al. (2019), FA fails on a 784-200-2-200-784 MNIST autoencoder and does not separate digits in
  the 2-unit layer.** Agrees. With a 784-256-2-256-784 autoencoder, FA's reconstructions at k = 2 are nearly
  the same blurred image for every input (F9) and on MNIST its error equals that of the best untrained-hidden-layer
  network (0.6602 vs 0.6609, T7, S4). We add that DFA behaves the same way, that the failure extends well beyond k = 2 (FA is
  worse than PCA at every width), and that it holds on Fashion-MNIST.
- **Launay et al. (2019), a DFA "bottleneck effect" from limiting trainable units below about 100 of 800.**
  Partly agrees. With physically narrow layers, DFA's accuracy and early-layer alignment fall sharply at
  k <= 4-8 (T1, T3). But in our repeat of their manipulation (4a: BN-256 with m of 256 units trainable),
  removing trainable units did not measurably change the gap to BP (m = 4 against m = 256: FA +0.04 points,
  interval -0.15 to 0.22; DFA -0.03, -0.23 to 0.17; eight seeds, H5 inconclusive), while removing the units
  themselves raised it to 1.67 (FA) and 5.00 (DFA) points at k = 4 (T8, T11, T1, F10). Under our conditions (MNIST, tanh, 256-unit layers), lack of
  information flow, not lack of trainable weights, appears to be the main cause. Their CIFAR-10 setting is
  harder, which may explain a stronger mask effect there; this was not tested.
- **Hao et al. (2026), FA's deep-layer alignment collapses with depth; DFA's deep-block alignment is near zero;
  cosine and accuracy can disagree.** Mixed. FA's alignment falls with depth in every layer (H3 supported; MNIST
  layer 1: 0.52 at L = 2, 0.27 at L = 12; T6). But DFA's alignment in plain MLPs is far from zero: 0.5-0.85 in
  early layers for L <= 8 and for Fashion-MNIST at L = 12, dropping to 0.2-0.35 on MNIST at L = 12, and to
  0.00-0.14 only in the last hidden layer at L = 12 (T6). Their
  warning that cosine can mislead is borne out: DFA on MNIST at L = 12 has alignment of about 0.2-0.35 yet an
  accuracy gap of only 1.46 points (T5, T6), and FA's bottleneck layer is the best-aligned layer exactly where
  its accuracy is failing (T3). Their frozen-block baseline, adopted here as Frozen, shows that random feedback
  never becomes useless in our depth range (H4 refuted; depth utility 5.8-9.6 points at L = 12).
- **Caillon et al. (2026), GrAPE.** Not tested here; it motivates the follow-up on how much exact feedback is
  needed (section 11).
- **Refinetti et al. (2021), align then memorise, from the bottom layers up.** Consistent in outline: alignment
  rises from near zero after the first 10-30 steps in every layer (F4). We do not see a clear bottom-to-top
  order: at k = 32 the bottleneck layer (layer 3) aligns first (F4).
- **Nøkland (2016), DFA trains very deep networks.** Consistent: DFA's accuracy gap at L = 12 is 1.46 (MNIST)
  and 0.64 (Fashion-MNIST) points, smaller than FA's 3.00 and 2.84 (T5).

*A fresh literature search for "feedback alignment bottleneck" and "feedback alignment depth" (SPEC section 16)
has not yet been done; it is listed for the authors before the paper is written.*
