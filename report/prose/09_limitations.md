The spec's list (above) still applies. The work itself revealed the following, roughly in order of how much
they could change a conclusion.

- **Two changes were made after seeing results.** The learning-rate search was widened (v1.1) because 30
  configurations ended at the edge of the tried range, and ablation 4a got five extra seeds (v1.2) because H5
  was inconclusive. Both were applied by fixed rules to every affected configuration and are logged as
  deviations, and the first changed no Tier 1-2 number or verdict. But the decision to collect more data for
  H5 was taken after seeing its interval, which makes its final verdict weaker evidence than H1-H4, whose
  rules and data were fixed in advance. The extra seeds left H5 inconclusive and moved both means toward zero
  (section 8 gives the three-seed values), so they did not favour the hypothesis.
- **Fixed 30-epoch budget.** At k = 2-4 the FA and DFA validation curves are still rising at epoch 30 on MNIST
  (F11), so the largest gaps may partly reflect slower learning rather than a lower ceiling. For Frozen
  autoencoders, SGD does not converge in 30 epochs even at rate 30; their SGD-trained baseline is 10-20 % above
  its own optimum at k = 8-32 (D-35, T7).
- **Learning-rate selection uses one pilot seed.** Each configuration's rate is chosen from single seed-100
  runs, so the choice carries seed noise. After three extra extension steps, five configurations still had
  their best rate at the edge (four Frozen autoencoders and DFA with ReLU at k = 4; T9).
- **H2's statistic is dominated by the narrowest widths.** It averages layers 1-2 over k in {16, 8, 4, 2};
  the FA-DFA difference comes mostly from k = 2 and 4 and reverses sign at k = 256 (T3). The verdict
  describes the narrow regime only.
- **Cosines across layers of different size are not strictly comparable.** The bottleneck layer's update has
  k x 256 entries, the others 256 x 256 or more. Per-layer M1 values are best compared across methods and
  widths for the same layer.
- **One GPU type, one operator.** Every run was made by the lead on Colab T4 GPUs with one software stack.
  This removes between-worker variation (and one rerun reproduced every number exactly), but nothing was
  tested on other hardware or library versions.
- **Five seeds (three in Tiers 3-4, eight in 4a).** Intervals at k = 2 are wide (e.g. MNIST DFA gap 9.74-14.83
  points, T1), and no correction for multiple comparisons is applied across the many cells.
- **The mask ablation also changes the random mask with the seed.** Each seed draws its own set of trainable
  units, so mask-to-mask variation is part of the seed variance in 4a.
- **Readout at k <= 4.** A linear probe on 2-4 units is limited even for BP, so only readout gaps are
  interpreted there (T4).
- **Checkpoints of slot w3 are not in the local store.** They could not be downloaded through the Colab
  command line and remain on the lead's Google Drive; no table depends on them.
