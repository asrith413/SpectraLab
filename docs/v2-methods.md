# SpectraLab V2 architecture and methodology

```mermaid
flowchart TD
  A["Complex I/Q window"] --> F["Multi-scale convolutions"]
  F --> R["Residual blocks and attention"]
  R --> Z["Compact pooled embedding"]
  Z --> C["Classification logits"]
  Z --> S["SNR head"]
  Z --> D["Waveform decoder"]
  C --> O["Open-set scoring"]
  Z --> O
  O --> T["Known-only threshold"]
```

The offline SpectraNet encoder combines kernels of widths 3, 5 and 7, residual convolutions, channel weighting, temporal weighting and average and standard-deviation pooling. It accepts 128 or 256 complex samples. The default prototype uses a 64-dimensional embedding. Normalized inputs share a common measured RMS scale with aligned clean references when supplied. The application reconstruction path also supports 16, 32, 64 or 128 scalar bottlenecks.

The training loss adds cross-entropy to configurable contributions from SNR regression, aligned waveform MSE and supervised contrastive learning. The contrastive branch uses a random phase rotation as a label-preserving paired view. The current experiment does not isolate the gradient effects of joint training or report a gain from it. [Supervised contrastive learning](https://arxiv.org/abs/2004.11362)

For logits (z) and temperature (T), energy is (-T log sum_k exp(z_k/T)). Mahalanobis uses squared distance to the nearest known centroid after whitening by a shrunk, pooled training covariance. The prototype score uses squared Euclidean distance in the same embedding. Classifier confidence uses one minus the largest known softmax probability. For each score, a strict comparison above a quantile from held-out known calibration windows determines rejection. [Energy scoring](https://proceedings.neurips.cc/paper_files/paper/2020/hash/f5496252609c43eb8a3d147ab9b9c006-Abstract.html)

Known test accuracy includes every known test window. The open-set classification rate curve plots accepted and correctly classified known windows against accepted unknown windows as the rejection threshold changes. The integral is OSCR. AUROC rates only the score ordering, and FPR at 95% TPR is the smallest observed known rejection rate at or above that unknown recall. The calibrated operating point, its observed FPR and the raw-score ranking are distinct results.

Integrated Gradients follows the straight line from zero input to the normalized waveform and attributes the selected class logit to I/Q samples. The completeness check compares the sum of signed contributions with the logit difference. Attribution depends on the baseline and describes model sensitivity. [Integrated Gradients](https://proceedings.mlr.press/v70/sundararajan17a.html)

## External I/Q benchmark contract

The offline command accepts a directory with `development.npz`, `development.json`, `test.npz`, `test.json` and `dataset-manifest.json`. NPZ files contain numeric `iq` arrays of shape `[N,2,128]` or `[N,2,256]`. Optional `reference_iq` enables reconstruction loss. Each JSON row gives `id`, `label`, `group`, `split` and `snr`. Use original capture IDs for grouping and place an entire capture in one split. Use `snr_weight: 0` when SNR labels are unavailable and `reconstruction_weight: 0` when aligned references are unavailable.

Record the dataset source, license, grouping method, ordered known labels, held-out label and four SHA-256 file digests. Unknown classes appear only in the test partition. The runner selects checkpoints on validation loss and fits the rejection cutoff on the distinct known calibration partition. It opens the test file after both steps.

DeepSig publishes historical RadioML samples under CC BY-NC-SA 4.0 and flags known errata. Its original 2016 pickle conversion tool remains local-only for files with verified provenance. Use documented capture groups or explicitly report that recording independence is unavailable. The present evaluation has no RadioML, GNU Radio or SDR result. [DeepSig dataset notes](https://www.deepsig.ai/datasets/) · [Over-the-air modulation classification](https://arxiv.org/abs/1712.04578)
