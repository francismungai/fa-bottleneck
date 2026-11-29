- **How much exact feedback repairs the failures?** The failures are concentrated around the narrow layer:
  before it for DFA, after it for both rules (F3, F4). A direct test is to give exact (BP) feedback to only
  some layers, for example the layer after the bottleneck, or only the layers before it, and measure how much
  of the gap at k = 2-4 closes; a second axis is the fraction of training steps that use exact BP, in the
  spirit of GrAPE (Caillon et al., 2026), and a third is learned feedback (Lansdell et al., 2019).
- **Why DFA loses upstream alignment at small k, and why FA's post-bottleneck layer anti-aligns.** Both are
  measured but unexplained (section 7). Tracking M4 (weight alignment) per layer over training, and
  reinitialising or freezing single feedback matrices, could separate the explanations offered there.
- **Longer training at k = 2-4.** Validation accuracy is still rising at epoch 30 (F11). Training to
  convergence would show whether the gaps are a lower ceiling or slower learning.
- **H5 with more mask sizes and widths.** The mask ablation was run only at BN-256 with m = 256, 64, 16, 4,
  where it found no effect (T8, T11).
  Running it at the widths where the physical gap opens (k = 8, 4, 2) would compare the two causes directly
  where the effect is large.
- **Activation and optimizer.** ReLU made both rules worse and broke DFA at k = 4; Adam narrowed FA's gap at
  k = 4 (T8, three seeds). Both deserve full-tier runs.
- **Harder data and other architectures.** The study covers small fully connected networks on MNIST-type data
  only. Convolutional networks and CIFAR-10 are where FA and DFA are known to struggle (Bartunov et al., 2018;
  Launay et al., 2019; Refinetti et al., 2021) and where bottlenecks are built into the architecture.
- **Autoencoders.** Random feedback does far worse at reconstruction than at classification here (T7). Whether
  this is a property of the reconstruction loss (784 outputs, one random matrix per layer) or of the bottleneck
  is open.
