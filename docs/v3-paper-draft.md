# Open-set recognition of high-order QAM under synthetic RF domain shift

**Paper draft · SpectraLab V3**

## Abstract

We study whether hybrid radio-frequency descriptors improve detection of unseen modulation classes in a residual I/Q classifier. Source-grouped experiments hold out 64QAM and 4PAM together. We evaluate matched configurations in an in-house simulator, replicate raw and hybrid models on three datasets at five training seeds and compare on a block-separated subset of RadioML 2016.10A. Hybrid models average 11.8% 64QAM recall against a raw model's 8.9%, alongside a rise in known false-positive rate from 10.5% to 14.1%. On RadioML, a raw eight-epoch model reaches 80.8% known accuracy and 0.530 unknown AUROC. The results quantify the gap between known-class accuracy and reliable rejection of related unseen modulations. The contribution is a reproducible matched experimental protocol and failure analysis.

## 1. Background

RadioML supplies an independently generated public baseline for modulation recognition [1,2]. Supervised contrastive loss lets same-class embeddings share neighborhood structure [3]. Mahalanobis and energy-based scoring provide established approaches to evaluating novelty from embeddings and logits [4,5]. We use these techniques to study sensitivity to phase, spectral features and channel mismatch. The evaluation separates model selection from threshold estimation and testing.

## 2. Models and calibration

Each branch processes a sampled window of complex baseband I/Q. A residual 1-D encoder produces a pooled embedding. The hybrid branch combines the embedding with descriptors of amplitude, phase increments, cumulants and band power standardized on the training split. Auxiliary objectives include nominal SNR regression, supervised contrastive loss and optional reference reconstruction. Validation loss selects a checkpoint. For the primary score, the known training classes estimate centroids and a pooled shrinkage covariance. For embedding $z$, define

$$
s(z)=\min_{k\in K}(z-\mu_k)^\mathsf{T}\Sigma^{-1}(z-\mu_k).
$$

Rejection applies one cutoff estimated on known calibration windows. We report observed FPR because the operating point can shift when the test channel or source changes.

## 3. Experiments

Training, validation and calibration contain BPSK, QPSK and 16QAM only. Test adds 64QAM and 4PAM together. The internal simulator uses six nominal SNRs and holds all noise variants of a waveform source together. Each matched comparison preserves final test identities and hashes. We use paired source bootstraps for matched recall and FPR differences. RadioML comparisons use identical archive-index test subsets with discarded gaps. Its archived synthetic I/Q lacks physical capture identifiers. We evaluate both within-corpus training and transfer with the in-house weights and thresholds frozen. See the [experiment protocol](V3_EXPERIMENT_PROTOCOL.md).

## 4. Results

| Setting | Raw unknown AUROC | Hybrid unknown AUROC | Raw 64QAM recall | Hybrid 64QAM recall | Raw / hybrid FPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Synthetic, three datasets and five seed mean | 0.544 | 0.557 | 8.9% | 11.8% | 10.5% / 14.1% |
| RadioML within-corpus | 0.530 | 0.516 | 10.8% | 9.4% | 11.7% / 10.9% |
| Unadapted synthetic-to-RadioML | 0.476 | 0.603 | 3.1% | 30.9% | 9.8% / 21.4% |

Hybrid results depend on the test domain and operating point. Adding supervised contrastive learning to the hybrid branch improved combined unknown recall on two exploratory datasets with larger improvements for 4PAM than for 64QAM. Increasing independent sources and adding simulated channels each failed to improve 64QAM recall on the matched A test. The external raw classifier's 98.6% accuracy at +18 dB coexisted with weak open-set performance across SNRs. The MSE decrease in the temporal decoder did not translate to positive output SNR gain. See the [complete results](v3-research-report.md).

### 4.1 Matched six-model T4 comparison

A subsequent protocol retrained the six primary classifiers and three supervised contrastive controls on three fresh datasets for 14 epochs each. The 27 CUDA trials used one Tesla T4 and FP16 mixed precision. Hybrid plus contrastive learning led in known macro F1 (60.30%) and unknown AUROC (0.6253). Existing SpectraNet had 13.37% 64QAM recall with 11.98% FPR. The proposed temporal-statistics V3 had 12.33% 64QAM recall with 9.43% FPR. Its frozen external AUROC was 0.7320 and the observed known FPR shifted to 28.67%. These measurements support a domain-shift limitation around threshold transfer. [Six-model comparison](v3-primary-results.md)

## 5. Limitations and conclusion

The evidence comes from short windows, overlapping within-corpus test use across seed repeats, two held-out classes and an external archive lacking capture IDs. The main changes are established methods and no architecture novelty is claimed. GPU scaling across training budgets, independent over-the-air validation, a matched long-budget baseline suite and robust open-set policy evaluation remain future work. Class-logit attribution [6] can help diagnose confusion between 64QAM and 16QAM and remains insufficient to validate physical explanations. This evaluation does not support promotion of a replacement detector.

## References

1. T. J. O'Shea and N. West, “Radio Machine Learning Dataset Generation with GNU Radio,” Proc. GNU Radio Conf., 2016. [Original paper](https://pubs.gnuradio.org/index.php/grcon/article/view/11)
2. DeepSig, “RadioML 2016.10A,” curated archive hosted by J. Rothe, Zenodo. [DOI 10.5281/zenodo.18397070](https://doi.org/10.5281/zenodo.18397070)
3. P. Khosla et al., “Supervised Contrastive Learning,” NeurIPS, 2020. [Proceedings](https://proceedings.neurips.cc/paper/2020/hash/d89a66c7c80a29b1bdbab0f2a1a94af8-Abstract.html)
4. K. Lee, K. Lee, H. Lee, and J. Shin, “A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks,” NeurIPS, 2018. [Proceedings](https://papers.neurips.cc/paper_files/paper/2018/hash/abdeb6f575ac5c6676b747bca8d09cc2-Abstract.html)
5. W. Liu, X. Wang, J. Owens, and Y. Li, “Energy-based Out-of-distribution Detection,” NeurIPS, 2020. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2020/hash/f5496252609c43eb8a3d147ab9b9c006-Abstract.html)
6. M. Sundararajan, A. Taly, and Q. Yan, “Axiomatic Attribution for Deep Networks,” ICML, 2017. [Proceedings](https://proceedings.mlr.press/v70/sundararajan17a.html)
