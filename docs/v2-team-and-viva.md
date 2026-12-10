# V2 teammate and viva guide

## Demo sequence

1. Show a known I/Q window in Detection Lab and explain nominal, measured and estimated SNR.
2. Show the V2 detector score table and the tradeoff between unknown recall and known false positives.
3. Open Neural Network Explorer and compare score curves at the same SNR. Use the activation control to demonstrate a forward value and its local gradient.
4. Show the actual checkpoint attribution and explain the zero-input baseline.
5. End with the measured limitation. Mahalanobis worked better on 4PAM and failed to generalize to 64QAM under the tested conditions.

## Viva questions

- **What makes the task open set?** Both models and cutoff fitting use known classes. The final evaluator includes a modulation the classifier did not train on.
- **What is the bottleneck?** A learned vector of 16, 32, 64 or 128 scalar activations from a 256-scalar input. The historical tensor has 512 scalars at default width.
- **Why are held-out waveform IDs important?** The same source can appear at multiple noise levels. Keeping a source in one partition avoids learning from a cleaner or noisier copy of a test waveform.
- **Why can a better denoiser be a weak detector?** Reconstruction quality compares output with the clean reference. The anomaly score compares the noisy input with its reconstruction, and noise can dominate that residual.
- **Why report recall with FPR?** An aggressive threshold can detect more unknowns by rejecting known signals too. The paired rates show whether the tradeoff improved.
- **What is the role of attention?** Channel and sample positions receive learned weights before pooling. The present study does not isolate their effect.
- **What can the attribution explain?** It measures how changing this normalized window along the baseline path changes one output logit. It does not establish what physically caused the RF signal.

## Paper outline

Frame the contribution as a reproducible comparison of noise-aware open-set scores. Cover prior RF recognition and OOD methods, formal scoring, matched data splits, frozen study and ablation, holdout-specific results, and limitations. Place the SpectraNet prototype in an exploratory subsection. Discuss external, hardware and replication work as pending evidence. [Methods and references](v2-methods.md) · [Measured report](v2-research-report.md)
