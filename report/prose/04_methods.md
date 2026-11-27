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
layer always gets the true gradient. Frozen trains only the output layer. The rules are implemented by hand
and verified against automatic differentiation in float64 (relative error below 1e-8).

**Training.** SGD with momentum 0.9 (no Nesterov, no weight decay), batch size 128 (last partial batch kept),
30 epochs, constant learning rate, no early stopping. The reported test metric is the one at the epoch with
the best validation metric (accuracy for classifiers, MSE for autoencoders); the final epoch is also recorded.
Seeds 0-4 (Tiers 1-2) or 0-2 (Tiers 3-4); each seed fixes three independent streams (forward weights `seed`,
feedback `1000 + seed`, data order `2000 + seed`), so all methods with one seed start from the same weights and
see the same batches.

**Learning-rate selection.** For each dataset, method and family, seed-100 pilot runs over a reference grid
(0.3 to 0.001; 0.01 to 0.0001 for Adam) at the reference architecture give lr_ref. Each configuration then runs
pilots one step either side of lr_ref on the 1-3 ladder and takes the best on validation, extending once more
in the same direction if the pick is at an edge. Main runs use the chosen rate. Pilots never enter results
tables; all are listed in T9.

**Measurements.** At steps 0, 10, 30, 100, 300 and 1,000 and the end of every epoch, on the probe set: per
hidden layer the cosine between the rule's and BP's weight update (M1), the per-example cosine of the error
signals (M2), the norm of BP's update (M3; values below 1e-7 mark M1 and M2 invalid), the alignment of forward
weights with feedback (M4), the fraction of saturated units (M5) and the update-size ratio (M6). At the end of
training: a linear softmax readout per layer (M7; Adam, lr 0.001, batch 256, 20 epochs, test accuracy), the
participation ratio of each layer's activations (M8), and for autoencoders the test MSE and a reconstruction
grid (M9).

**Statistics.** Means and sample standard deviations over seeds; method comparisons are paired by seed with
95% t-intervals; diverged and failed runs are excluded and counted. Verdict rules are in section 6.
