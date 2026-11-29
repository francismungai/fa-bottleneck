**Datasets.** MNIST and Fashion-MNIST (torchvision). The 60,000 official training images are split into
50,000 training and 10,000 validation images by one fixed permutation (NumPy `default_rng(12345)`); the
official 10,000 test images are the test set. Pixels are divided by 255, then standardised with the scalar
mean and population standard deviation of the 50,000 training images, and flattened to 784 values. No
augmentation. The first 1,024 validation images form the fixed probe set for all alignment measurements.

**Architectures.** Fully connected, tanh hidden units, linear outputs, no normalisation, dropout or residual
connections. BN-k: 784-256-256-k-256-10, k in {256, 128, 64, 32, 16, 8, 4, 2} (the bottleneck is hidden
layer 3). D-L: 784, L layers of 256, 10, L in {2, 4, 6, 8, 12}. AE-k: 784-256-k-256-784 (bottleneck at
hidden layer 2). Forward weights are Glorot-uniform, biases zero; feedback matrices are Glorot-uniform with
their own shapes, drawn once per run and never updated.

**Learning rules.** With rows as examples, a[l] = h[l-1] W[l]^T + b[l], h[l] = tanh(a[l]), output
z = h[L] W[L+1]^T + b[L+1]. The output error is e = (softmax(z) - onehot(y))/B for classification
(mean cross-entropy) and e = 2(z - x)/(784 B) for the autoencoder (mean squared error). With
delta[L+1] = e and f'(a[l]) = 1 - h[l]^2:
BP: delta[l] = (delta[l+1] W[l+1]) * f'(a[l]);
FA: delta[l] = (delta[l+1] FB[l+1]) * f'(a[l]), using FA's own delta from the layer above;
DFA: delta[l] = (e DB[l]) * f'(a[l]).
Every rule updates with gW[l] = delta[l]^T h[l-1] and gb[l] = sum over the batch of delta[l]; the output
layer always gets the true gradient. Frozen trains only the output layer, so its hidden layers keep their
seeded initial weights. The rules are implemented by hand and verified against automatic differentiation in
float64 (relative error below 1e-8).

**Experiment tiers.** Tier 1: BN-k classifiers, all eight widths, both datasets, BP, FA, DFA and Frozen.
Tier 2: D-L classifiers, five depths, both datasets, all four methods. Tier 3: AE-k autoencoders, eight widths,
both datasets, all four methods. Tier 4: ablations on MNIST only.
- 4a, alignment-capacity mask: BN-256, but only m of the 256 units of hidden layer 3 (m = 256, 64, 16, 4,
  chosen by a fixed random mask per seed, stream 3000 + seed) update their incoming weights and bias; all 256
  units still pass information forward and pass error signals down. BP is masked the same way and the gap is
  measured against masked BP. Frozen is left out (it would be identical for every m).
- 4b, activation: ReLU hidden units with He-uniform initialisation (feedback stays Glorot-uniform), k = 256,
  32 and 4.
- 4c, optimizer: Adam instead of SGD with momentum, reference grid 0.01, 0.001 and 0.0001, k = 256, 32 and 4.
- 4d, bottleneck position: k = 8 placed at hidden layer 1, 2, 3 or 4 of the BN network.

**Training.** SGD with momentum 0.9 (no Nesterov, no weight decay; Adam in 4c), batch size 128 (last partial
batch kept), 30 epochs, constant learning rate, no early stopping. The reported test metric is the one at the
epoch with the best validation metric (accuracy for classifiers, MSE for autoencoders); the final epoch is also
recorded. A run whose loss becomes non-finite stops and is recorded as `diverged`; diverged runs count as the
worst result when choosing a learning rate and are excluded from means.

**Seeds.** Seeds 0-4 in Tiers 1 and 2; 0-2 in Tier 3 and in ablations 4b-4d; 0-7 in ablation 4a (the spec's
three plus five more, added so that H5 could be decided; see section 8). Each seed fixes three independent
random streams: forward weights (`seed`), feedback matrices (`1000 + seed`) and data order (`2000 + seed`). All
methods with one seed therefore start from the same forward weights and see the same batches, and every
comparison between methods is paired by seed.

**Learning-rate selection.** Each configuration (dataset, architecture, method) gets its own constant rate,
chosen on validation with seed-100 pilot runs that never enter the results tables (all are listed in T9).
1. Reference grid: at the family's reference architecture (BN-256, D-4, AE-256; per ablation its widest
   setting, BN-8 at position 3 for 4d), pilots at 0.3, 0.1, 0.03, 0.01, 0.003 and 0.001 (Adam: 0.01, 0.001,
   0.0001) give lr_ref.
2. Local grid: every configuration runs pilots one step either side of lr_ref on the 1-3 ladder
   (..., 1, 0.3, 0.1, 0.03, 0.01, ...) and takes the best. If the best sits at an edge, the grid is extended
   one step further in that direction. The spec allows this once; in the study as run it was repeated while
   the newest rate was still the best, up to three times (section 8, release v1.1).
3. Main runs at the chosen rate.
The selection metric is best-epoch validation accuracy for classifiers (ties to the lower validation loss) and
best-epoch validation MSE for autoencoders; remaining ties go to the lower rate.

**Measurements.** At steps 0, 10, 30, 100, 300 and 1,000 and the end of every epoch, on the probe set: per
hidden layer the cosine between the rule's and BP's weight update (M1), the per-example cosine of the error
signals (M2), the norm of BP's update (M3; values below 1e-7 mark M1 and M2 invalid; none occurred), the
alignment of forward weights with feedback (M4), the fraction of saturated units (M5) and the update-size
ratio (M6). At the end of training: a linear softmax readout per layer (M7; Adam, lr 0.001, batch 256,
20 epochs, test accuracy), the participation ratio of each layer's activations (M8), and for autoencoders the
test MSE and a reconstruction grid (M9).

**Baselines.** Frozen (hidden layers left at their initial weights, output layer trained by the same protocol)
is the "no useful hidden-layer learning" baseline. For autoencoders two further references are computed
without training: PCA with k components fitted on the training split (the best linear autoencoder), and the
least-squares optimum of the Frozen decoder, which is the best test error any training of the Frozen output
layer could reach (added in Phase 3; section 8, D-35).

**Statistics.** Means and sample standard deviations over seeds; method comparisons are paired by seed with
95% t-intervals; diverged and failed runs are excluded and counted in every table. Verdict rules are in
section 6.

**Compute and releases.** Every run was made on one Google Colab T4 GPU (torch 2.14.1+cu130, Python 3.13)
by the lead, through the Colab command-line interface, in three sessions: release v1.0.2 (the whole study,
1,774 runs, 8.96 h), v1.1 (wider learning-rate extension, 79 runs) and v1.2 (extra 4a seeds, 60 runs). The
training code is identical in all three releases; one v1.0.2 run repeated at v1.1 reproduced every logged
number exactly.
