- **Activation function:** the fixed nonlinear function a unit applies to its weighted input; tanh here (ReLU
  in ablation 4b).
- **Adam:** an optimizer that scales each weight's step by running estimates of its gradient's mean and
  variance (ablation 4c).
- **Alignment (gradient cosine, M1):** the cosine between the weight update a rule proposes and the true BP
  gradient for the same layer; 1 means the same direction, 0 unrelated, negative opposed.
- **Autoencoder:** a network trained to reproduce its input at the output, here through a narrow middle layer.
- **Backpropagation (BP):** the standard learning rule, which sends the output error backward through the
  transposes of the forward weights to give each layer its exact gradient.
- **Bottleneck (BN-k):** a hidden layer much narrower than the others; k is its number of units.
- **Breakpoint k\*:** the largest bottleneck width at which a method's accuracy gap to BP exceeds 2 points
  with a 95 % interval that excludes zero.
- **Confidence interval (95 %):** a range computed from the seed-to-seed differences (t-distribution) so that,
  over repeated experiments, 95 % of such ranges would contain the true mean difference.
- **Depth utility:** a method's test accuracy minus that of the Frozen baseline; it measures how much training
  the hidden layers helped.
- **Direct feedback alignment (DFA):** a rule that sends the output error straight to every hidden layer
  through a separate fixed random matrix.
- **Diverged run:** a run whose loss became infinite or not a number, which is stopped and excluded from means.
- **Epoch:** one pass through all 50,000 training images.
- **Error signal (delta):** the per-unit quantity a learning rule propagates to decide how each layer's
  weights change.
- **Feedback alignment (FA):** a rule like BP but with fixed random matrices in place of the transposed forward
  weights on the backward path.
- **Feedback matrix:** a fixed random matrix used by FA or DFA to carry error signals; drawn once per run and
  never trained.
- **Frozen baseline:** the network with its hidden layers left at their random initial weights and only the
  output layer trained.
- **Gap to BP:** BP's test accuracy minus the method's, paired by seed (for autoencoders, the method's test
  error minus BP's).
- **Glorot (Xavier) initialisation:** random initial weights drawn uniformly with a range set by the number of
  inputs and outputs of the layer.
- **He initialisation:** the analogue of Glorot initialisation suited to ReLU units.
- **Hidden layer:** a layer between the input and the output.
- **Learning rate:** the step size of each weight update; chosen separately for every configuration here.
- **Least-squares optimum (Frozen decoder):** the best possible test error of a Frozen autoencoder, computed by
  fitting its trainable output layer exactly instead of by SGD.
- **Linear readout (M7):** a separate linear classifier trained on one layer's activations to measure how much
  class information that layer holds.
- **Mask ablation (4a):** keeping a layer at full width but letting only m of its units learn.
- **MNIST / Fashion-MNIST:** standard sets of 28 x 28 grey images of handwritten digits and of clothing items,
  each with 10 classes.
- **Momentum:** an SGD variant in which each step adds a fraction (0.9 here) of the previous step.
- **Paired comparison:** comparing two methods seed by seed, which removes the variation shared by runs with
  the same seed.
- **Participation ratio (M8):** a measure of how many dimensions a layer's activity effectively uses.
- **PCA baseline:** the reconstruction error of principal component analysis with k components, the best any
  linear autoencoder can do.
- **Perceptron:** an early model neuron that sums weighted inputs and applies a threshold.
- **Pilot run:** a seed-100 run used only to choose a learning rate.
- **Probe set:** the fixed 1,024 validation images on which alignment is measured.
- **ReLU:** the activation max(0, x).
- **Saturation (M5):** the fraction of tanh units whose output is close to +1 or -1, where they barely learn.
- **Seed:** the number that fixes the random initial weights, feedback matrices and data order of a run.
- **SGD:** stochastic gradient descent, updating weights after each batch of 128 images.
- **tanh:** the hyperbolic tangent activation, with outputs between -1 and 1.
- **Weight alignment (M4):** the cosine between a layer's forward weights and the feedback matrix that stands
  in for them.
- **Weight transport problem:** the objection that BP needs each backward connection to know the exact forward
  weight it mirrors, which real neurons are not known to do.
