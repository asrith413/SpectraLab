# SpectraLab V3 experiment protocol

## Synthetic data and split

Train the known classes BPSK, QPSK and 16QAM. Hold out 64QAM and 4PAM together. Generate 128 complex baseband samples per window. For each waveform source, generate six observations at nominal SNRs of −12, −6, 0, 6, 12 and 18 dB. Keep all six observations together. Development splits contain known classes only. Validation selects the checkpoint by loss. Fit the embedding centroids and pooled regularized covariance on training data. Fit each rejection threshold on the separate known-only calibration split at 10% nominal FPR, then apply the unchanged threshold to test data.

Use 72 training sources per known class in the matched trial, 20 validation sources and 32 calibration sources per known class. Test uses 32 held-out sources per class and 960 windows overall. Test covers AWGN, short simulated Rayleigh and Rician multipath, and their associated Doppler ramp and I/Q mismatch implementation. These are simplified simulations. Compare doubling the training sources and adding channel diversity as two distinct interventions on dataset A. The latter changes the development channel mix for all three development partitions, including calibration.

[The initial matrix](../configs/v3-small-matrix.json) crosses raw I/Q with hybrid descriptors and supervised contrastive loss on datasets A and B using seed 107. [The fresh replication](../configs/v3-replication-matrix.json) generates C, D and E with training seed 109. Raw and hybrid are evaluated again on C, D and E with four additional training seeds: 113, 127, 131 and 137. These repeats were frozen after the initial and first replication runs. They strengthen uncertainty estimates across training seeds within the simulator. They share each dataset's final test windows and do not add three independent waveform replications per seed.

A reconstruction ablation on C compares zero reconstruction weight, a dense reconstruction head and a temporal convolution decoder. Architecture and training decisions did not use RadioML test results.

## Outcomes and comparison

Report the V2 continuity score, regularized Mahalanobis distance to the nearest known-class centroid, as the primary V3 score. Report maximum-softmax complement, energy, squared prototype distance and cosine distance as secondary scores. For each score use the same direction, with larger values indicating unknown. Report known macro F1, observed FPR, unknown AUROC and separate 64QAM and 4PAM recall. Retain all tested scores and stratified outcomes. Classification, reconstruction and SNR diagnostics follow the manifest and active task weights.

For matched tests, require identical test hashes and window identities. Use 5,000 paired group-bootstrap draws for changes in recall and FPR. Report separate overall, 64QAM and 4PAM effects. The five-seed summary reports descriptive crossed bootstrap intervals over the three datasets and five training seeds. These intervals have few independent dataset units and exclude additional simulator or capture variability. Avoid performance claims from overlapping reused test windows across seeds.

Promotion requires comparable observed FPR, more reliable 64QAM rejection, retained known classification and acceptable processing cost on an independently generated test. The roadmap targets absolute known accuracy of 85%, high-SNR known accuracy of 95%, unknown AUROC of 0.80 and 60% recall at 10% nominal known FPR. Treat improvements that raise observed FPR as a change in the operating point.

## RadioML 2016.10A

Use the [DeepSig original source and errata](https://www.deepsig.ai/datasets/) and [curated Zenodo archive](https://doi.org/10.5281/zenodo.18397070). RadioML 2016.10A was generated in GNU Radio. The subset uses BPSK, QPSK, QAM16, QAM64 and PAM4 at the same six SNR indices. Archive rows provide neither capture IDs nor cross-SNR waveform identities. Use contiguous index ranges 0–127, 256–287, 512–543 and 768–815 for train, validation, calibration and test, respectively, in each modulation/SNR cell. Known-only development uses the three known classes. Form 16-window index blocks within each cell as bootstrap surrogates. Leave unused ranges between partitions and reject any repeated exact window content among selected rows. Near duplicates and shared simulated sources can remain. Report external within-corpus and frozen-weight synthetic transfer separately.

Use the provided configurations for matched eight-epoch training, with the auxiliary SNR target coming from the nominal corpus labels. Reconstruction supervision is off since the archive contains no aligned clean references. The archive is distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Reproduce from the publisher’s archive. The repository and handoff contain aggregate results and provenance; the corpus, external per-sample outputs and weights are excluded.

## Integrity

The matrix runner requires committed scientific code and plans. Dataset manifests bind the protocol, implementation and approved profiles before training. Completed trials verify file digests on replay. Checkpoint selection uses validation loss. Recovery saves model, optimizer, scheduler, AMP scaler, best checkpoint and RNG at an epoch boundary. Final result publication uses an atomic directory rename.
