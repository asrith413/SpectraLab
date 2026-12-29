"""The words of the project guide. build_guide.py turns them into the PDF."""


def write(g):
    overview(g); radio(g); networks(g); signals(g); models(g); scores(g); detector(g); results(g)
    history(g); honesty(g); website(g); backend(g); running(g); repository(g); limits(g)
    g.h1("Every term defined")
    g.p("Terms are in alphabetical order. The chapters above explain the important ones in more depth.")
    g.glossary()


def overview(g):
    g.h1("The project in one page")
    g.p("Radio signals carry data using a pattern called a **modulation type**. A normal classifier learns a few types and then has to pick one of them for every signal, "
        "even when the signal is a type it has never seen. SpectraLab is about the harder question: **can a system say \"I don't know this type\", and still work when the signal is noisy?**")
    g.figure_of("idea.png", "The idea behind the final detector. A signal is named, then checked against that name.")
    g.h2("What was built")
    g.bullets("**A signal simulator** that makes labelled radio signals with controlled noise and echoes.",
              "**Neural networks and scoring methods** that name a signal's type and measure how unusual it looks.",
              "**A final detector** that names a signal, repairs echoes, and checks how well the signal fits the pattern of the type it was given.",
              "**A website** where you can inspect signals, train models, run detectors, save results and export reports.",
              "**A record of every experiment,** including the ones that failed.")
    g.h2("What was found")
    g.table(("Question", "Answer from the final test"), [
        ("Does it name known types correctly?", "Yes in clean signals: 97.0% correct at 6 dB and above, and 80.5% over all noise levels."),
        ("Does it catch unknown types?", "Partly. Over all noise levels it catches 39% of 64QAM, 59% of 4PAM and 47% of 8PSK and 16PSK. At 6 dB and above it catches 66%, 87% and 82%."),
        ("How often is a known signal wrongly flagged?", "10.0% of the time. The target was 10%."),
        ("Did it pass its final test?", "**No.** It met five of six rules set in advance. Under strong echoes it wrongly flagged 16.2% of clean known signals, and the limit was 15%."),
        ("Does it work on real recordings?", "Not tested. The final detector has only been tested on simulated signals.")], (32, 68))
    g.note("One thing to keep straight.", "The website and the final detector are separate. The website runs the project's earlier models on short 128-sample signals. The final detector "
           "runs from Python scripts on 512-sample signals and is not on the website yet.", warm=True)
    g.h2("How to read this guide")
    g.p("Chapters 2 and 3 explain the radio and neural-network ideas from the beginning. Chapters 4 to 8 follow a signal from the simulator to the final result. Chapters 9 and 10 cover the project's "
        "history and how the results were kept fair. Chapters 11 to 14 cover the website, the code and how to run it. Chapter 16 defines every term.")


def radio(g):
    g.h1("Radio basics")
    g.h2("I and Q: how a radio signal is stored")
    g.p("A radio wave has a strength and a phase (its position within a cycle). A receiver removes the high carrier frequency and stores what is left as two numbers at each moment: "
        "**I** (in-phase) and **Q** (quadrature). Together they are one point on a flat plane. The distance from the centre is the strength, and the angle is the phase.",
        "A **sample** is one I/Q pair. A **window** is a fixed number of samples in a row. The website uses windows of 128 samples, and the final detector uses 512.")
    g.figure_of("signal-views.png", "One simulated QPSK signal shown three ways. The right panel shows the four points that carry the data.")
    g.h2("Modulation, symbols and constellations")
    g.p("A transmitter sends data as **symbols**. Each symbol is one point chosen from a fixed set, and that set is called the **constellation**. The modulation type is defined by its constellation.")
    g.bullets("**PSK (phase-shift keying)** puts points on a circle, so only the phase changes. BPSK has 2 points, QPSK 4, 8PSK 8 and 16PSK 16.",
              "**PAM (pulse-amplitude modulation)** puts points on a line, so only the strength and sign change. 4PAM has 4 points and 8PAM has 8.",
              "**QAM (quadrature-amplitude modulation)** uses a grid, so both strength and phase change. 16QAM has 16 points, 32QAM 32 and 64QAM 64.")
    g.figure_of("constellations.png", "The nine signal types. Every set is scaled to the same average power.")
    g.p("More points carry more data per symbol, but they sit closer together, so noise confuses them sooner. This is also why 64QAM is hard to tell from 16QAM: both are square grids with the same average power.")
    g.h2("Pulse shaping and the matched filter")
    g.p("Sending each symbol as a sudden jump would spread the signal over a wide range of frequencies. A **root-raised-cosine (RRC) filter** smooths the jumps. Its **roll-off** of 0.35 sets how much extra bandwidth is used. "
        "The receiver applies the same filter again, which is called a **matched filter**. The two together let each symbol be read cleanly at the right moment. This project uses **4 samples per symbol**, so one of four possible timing positions is the best one.")
    g.h2("Noise and SNR")
    g.p("**Noise** is random energy added to the signal. The simulator uses **additive white Gaussian noise (AWGN)**: random values from a bell curve, spread equally over all frequencies.",
        "**SNR (signal-to-noise ratio)** compares signal power with noise power, measured in decibels (dB):")
    g.formula("SNR in dB = 10 × log<sub>10</sub>(signal power / noise power)")
    g.table(("SNR", "Signal power compared with noise", "In practice"), [
        ("18 dB", "63 times stronger", "Very clean"), ("12 dB", "16 times stronger", "Clean"), ("6 dB", "4 times stronger", "Points start to smear"),
        ("0 dB", "Equal", "Hard"), ("−6 dB", "4 times weaker", "Very hard"), ("−12 dB", "16 times weaker", "Almost all noise")], (14, 38, 48), "The six noise levels used throughout the project.")
    g.p("In this guide, **clean** means 6 dB and above. The project uses three kinds of SNR value:")
    g.bullets("**Nominal SNR:** the level the simulator was asked for.", "**Realized SNR:** the level that came out once random noise was added to that window.", "**Estimated SNR:** what the detector works out from the received signal. Only this one is available in real use.")
    g.h2("Echoes and channels")
    g.p("The **channel** is everything between transmitter and receiver. Signals bounce off buildings and arrive several times with small delays. This is **multipath**, and its changes in strength are called **fading**. Echoes make neighbouring symbols overlap.")
    g.table(("Channel", "Meaning"), [("AWGN", "Noise only, with no echoes."), ("Rician", "One strong direct path plus weaker echoes. This is the mild case."), ("Rayleigh", "No fixed direct path. Every path is random. This is the strong case.")], (18, 82))
    g.figure_of("noise-and-echo.png", "Top: noise blurs 16QAM. Bottom: echoes smear QPSK even when there is almost no noise. Orange crosses mark the ideal points.", .92)
    g.p("The simulator also adds other flaws found in real receivers: a small **carrier frequency offset** (transmitter and receiver tuned slightly apart, so the points slowly rotate), **Doppler shift** (the same effect caused by movement), "
        "a random starting phase and gain, and a small **I/Q imbalance** (the I and Q channels amplified slightly differently).")


def networks(g):
    g.h1("Neural network basics")
    g.h2("The building blocks")
    g.bullets("**Neuron:** multiplies its inputs by **weights**, adds a **bias**, and passes on the result.",
              "**Layer:** many neurons working side by side. A network is layers stacked one after another.",
              "**Activation function:** a bend applied after a layer, so the network can learn more than straight-line rules. **ReLU** keeps positive values and turns negatives into zero. **GELU** is a smoother version. **Tanh** and **sigmoid** squeeze values into a fixed range.",
              "**Convolution (1D):** slides a small filter along the signal and looks for the same short pattern everywhere. The width of the filter is the **kernel size**, and the step it moves by is the **stride**.",
              "**Channel:** the output of one filter. More channels means more kinds of pattern. (This is a different meaning from a radio channel.)",
              "**Pooling:** summarises many positions into one number, such as their average.",
              "**Batch normalisation** and **layer normalisation:** rescale values inside the network so training stays stable.",
              "**Residual block:** adds a block's input back to its output. The block only has to learn a correction, which makes deeper networks easier to train.",
              "**Embedding:** the short list of numbers the network uses to summarise a signal just before the final answer.")
    g.h2("From scores to probabilities")
    g.p("The last layer gives one raw number per class, called a **logit**. **Softmax** turns the logits into positive numbers that add up to 1:")
    g.formula("p<sub>i</sub> = exp(z<sub>i</sub>) / Σ<sub>j</sub> exp(z<sub>j</sub>)")
    g.p("The class with the largest value is the network's answer. The numbers always add up to 1 over the **known** classes, so the network has no place to put \"none of these\". That is the root of the project's problem.")
    g.h2("Training")
    g.steps("Show the network a small group of signals, called a **batch**.",
            "Measure how wrong it is with a **loss function**. **Cross-entropy** is used for naming a class. **Mean squared error (MSE)** is used for rebuilding a signal.",
            "Work out how each weight affected the loss. This is **backpropagation**, and the result is the **gradient**.",
            "Move every weight a little in the direction that lowers the loss. The **optimizer** decides how (this project uses **AdamW**), and the **learning rate** sets the step size.",
            "Repeat. One pass through the training signals is an **epoch**.")
    g.h2("Overfitting")
    g.p("A network can memorise its training signals instead of learning the pattern. This is **overfitting**. In an early check for the final system, a model reached 100% on its training signals and only about 60% on new ones. "
        "Creating fresh training signals for every epoch removed most of that gap.")
    g.h2("Closed-set and open-set")
    g.bullets("**Closed-set:** every test signal is one of the types seen in training. The only question is which one.",
              "**Open-set:** some test signals are types never seen in training. The system must also decide whether to refuse. This is also called **unknown detection**, **novelty detection** or **out-of-distribution detection**.")
    g.p("In this project **unknown is the positive class**. A \"catch\" is an unknown signal that gets flagged, and a \"false alarm\" is a known signal that gets flagged.")


def signals(g):
    g.h1("How the signals are made")
    g.p("All training and main test signals come from the project's own simulator. No download is needed to train or test the final detector.")
    g.figure_of("simulator.png", "The simulator. The clean copy from before the noise step is also kept, so the denoising model can learn from it.")
    g.table(("Setting", "Final detector", "Website models"), [
        ("Known types", "BPSK, QPSK, 16QAM", "BPSK, QPSK, 16QAM by default"), ("Unknown types", "64QAM, 4PAM, 8PSK, 16PSK", "One held-out type, 8PSK by default"), ("Extra training types", "8PAM, 32QAM", "None"),
        ("Window length", "512 samples (about 128 symbols)", "128 samples (about 32 symbols)"), ("Noise levels", "−12, −6, 0, 6, 12, 18 dB", "The same six levels"), ("Channels", "AWGN, Rician, Rayleigh", "AWGN only"),
        ("Gain and phase", "Gain 0.8 to 1.2, any starting phase", "The same"), ("Carrier offset", "Up to ±0.003 cycles per sample", "The same"), ("Doppler and I/Q imbalance", "±0.001 cycles per sample and ±7%, with echoes only", "None"),
        ("Echo delays and average power", "0, 2 and 5 samples with 70%, 20% and 10%", "None")], (28, 40, 32), "Simulator settings.")
    g.h2("Normalisation")
    g.p("Each window is divided by its own **RMS** (root mean square) level, which is a measure of its average strength. The model then cannot use loudness as a clue, because loudness depends on distance and receiver settings and not on the modulation type. The code calls this rule `input-rms-v1`.")
    g.h2("Source groups and splits")
    g.p("One simulated waveform is copied at all six noise levels. Those six copies are one **source group**. If some copies were used for training and others for testing, the model would be tested on a signal it had already seen. "
        "This mistake is called **data leakage**. The code keeps each group in exactly one part of the data and stops if a group appears in two.")
    g.table(("Part", "What it is for", "Unknown types inside?"), [
        ("Training", "Teaching the network", "Never the test unknowns. The final models also see the extra types."), ("Validation", "Choosing the best epoch", "No"), ("Calibration", "Setting the cutoff", "No"), ("Test", "Measuring the final result, once", "Yes")], (18, 42, 40), "The four parts of the data.")
    g.table(("Per seed", "Training", "Validation", "Calibration", "Test"), [
        ("Final models (V8)", "18,000 fresh windows every epoch", "360", "1,728", "2,880"), ("Final detector test (V9)", "None, the V8 models were reused", "None", "5,184", "8,064"), ("Website pilot", "1,440 stored windows", "360", "540", "720")], (24, 32, 14, 15, 15), "How many windows were used. The two final tests each used three seeds.")
    g.h2("Why simulated signals")
    g.p("The project asks how noise and echoes affect the detection of unknown types. That needs exact labels and full control of the noise, which a simulator gives. The cost is that success on simulated signals does not prove success on real ones. "
        "Earlier versions were also tested on **RadioML 2016.10a**, a public dataset made by a different group. It is simulated too, so it tests a different simulator and not real recordings.")


def models(g):
    g.h1("The models")
    g.table(("Model", "Job", "Where it is used"), [
        ("Autoencoder (AE)", "Rebuild the received signal", "Website, stage 1"), ("Denoising autoencoder (DAE)", "Rebuild the clean signal from the noisy one", "Website, stage 1"), ("1D CNN", "Name the known type", "Website, stage 1"),
        ("Residual CNN and MLP", "Alternative classifiers for comparison", "Website, stage 1"), ("SNR estimator", "Estimate the noise level", "Website, stage 1"), ("SpectraNet", "Name the type and summarise the signal", "Stage 2 onward, final detector"),
        ("Hybrid SpectraNet", "SpectraNet plus measured signal features", "Stage 2 onward, final detector"), ("SpectraNet-V3", "Hybrid SpectraNet that also looks at each half of the window", "Stage 2"),
        ("Logistic classifier on signal features", "A small non-neural baseline", "Stages 2 and 3")], (31, 41, 28), "Every model in the project.")
    g.h2("Autoencoder and denoising autoencoder")
    g.p("An **autoencoder** squeezes a signal through a narrow middle (the **latent** or **bottleneck**) and rebuilds it. The part that squeezes is the **encoder**, and the part that rebuilds is the **decoder**. "
        "The hope was that a model trained on known types would rebuild unknown types badly, so a large rebuilding error would mean \"unknown\".")
    g.figure_of("autoencoders.png", "The two models have the same structure and different training targets.", .94)
    g.p("The **DAE** removed noise better: its error against the clean signal was 19.8% lower than the AE's. Neither model detected unknown types. Their AUROC was about 0.50, which is the same as guessing. A likely reason is that these networks rebuild most short waveforms about equally well, whatever the type.",
        "The website offers three rebuilding designs: the **historical** one, a true **bottleneck** with 16, 32, 64 or 128 latent numbers, and a **residual bottleneck**. An optional **spectral loss** also compares the frequencies of the rebuilt and clean signals.")
    g.h2("The simple classifiers")
    g.bullets("**1D CNN:** two convolution layers, an average over time, and one output layer. It has 2,931 parameters.", "**Residual CNN:** adds residual blocks and has 10,851 parameters. A plain CNN with the same number of parameters was trained too, so the effect of the residual connection could be judged fairly.",
              "**MLP (multilayer perceptron):** fully connected layers with no convolution. It uses **dropout**, which switches off random neurons during training to reduce overfitting.")
    g.h2("SpectraNet")
    g.p("SpectraNet is the project's own network. It has 101,765 parameters.")
    g.figure_of("spectranet.png", "SpectraNet as used in the final system.")
    g.steps("**Three filter widths at once.** Filters 3, 5 and 7 samples wide look for short and longer patterns. Each gives 16 channels, which makes 48.",
            "**Two residual blocks** build more complex patterns, first with 48 channels and then with 64. The signal is also shortened, so later layers see a wider stretch of it.",
            "**Two gates.** The **channel gate** turns useful channels up and others down. The **time gate** does the same for moments in the signal. This is a simple form of **attention**.",
            "**Summary over time.** The average and the spread (standard deviation) of each channel are kept, giving 128 numbers.",
            "**Embedding.** Those become 64 numbers that describe the signal.",
            "**Output.** A final layer gives one score per known type. The code also has optional outputs for noise level and a rebuilt signal, but the final models do not train them.")
    g.h2("Hybrid SpectraNet: adding measured features")
    g.p("The hybrid version joins the embedding with numbers measured directly from the signal. The setting is called `feature_mode`.")
    g.table(("Mode", "Extra numbers", "What they measure"), [
        ("`raw`", "0", "Nothing extra. This is plain SpectraNet."), ("`physical`", "7", "Average, spread and peak strength, two cumulants (C40 and C42), and the average phase step"), ("`frequency`", "16", "Power in 16 frequency bands"),
        ("`hybrid`", "23", "Physical and frequency together"), ("`symbol`", "19", "Symbol strengths after the matched filter: 17 points of their distribution and 2 power averages"), ("`hybrid_symbol`", "42", "All of the above")], (20, 16, 64), "Feature modes. The final system uses `raw` and `symbol`.")
    g.p("**Cumulants** are statistics that describe the shape of a distribution beyond its average and spread. C40 and C42 are standard clues for telling modulation types apart.")
    g.h2("How the final models are trained")
    g.table(("Setting", "Value", "Why"), [
        ("Training signals", "600 new sources per type per epoch", "Fresh signals stop the network from memorising"), ("Epochs", "15", "Short enough to train on a normal computer"), ("Batch size", "213 windows", "Keeps the number of training steps the same as without the extra types"),
        ("Optimizer", "AdamW, learning rate 0.001, weight decay 0.01", "**Weight decay** keeps weights small, which reduces overfitting"), ("Schedule", "Cosine", "The learning rate falls smoothly towards zero"),
        ("Gradient clipping", "1", "Limits the size of any single update"), ("Outlier exposure", "8PAM and 32QAM, weight 0.5", "Teaches the network to be unsure about unfamiliar types")], (24, 38, 38), "Training settings for the final models.")
    g.h3("Outlier exposure")
    g.p("Besides the known types, the network sees two extra types, 8PAM and 32QAM. It is trained to give them **equal probability for every class**, which means \"I am not sure\". The code refuses to use any known or test type for this. "
        "It helped with 4PAM, a close relative of 8PAM. It did not help with 64QAM, and training on unrelated extra types did not help at all.")
    g.h3("Contrastive learning")
    g.p("Some stage 2 models also used a **supervised contrastive loss**. It pulls the embeddings of same-type signals together and pushes different types apart. Each signal is paired with a copy turned by a random phase, because turning a signal does not change its type. The final models do not use it.")
    g.h2("Explaining a prediction")
    g.p("**Integrated gradients** shows which samples pushed the network towards its answer. It moves step by step from an all-zero signal to the real one and adds up each sample's effect. The **completeness error** checks that the effects add up to the change in the output. The code is in `explain.py`, and the Neural Network Explorer page shows one example.")


def scores(g):
    g.h1("Scores and cutoffs")
    g.p("Every detector here works the same way: compute one **anomaly score**, where a higher value means stranger, and flag the signal when the score is above a **cutoff** (also called a **threshold**).")
    g.table(("Score", "How it is computed", "Idea"), [
        ("Reconstruction error (AE, DAE)", "Average of (input − rebuilt)<super>2</super>", "Strange signals are rebuilt badly"), ("Softmax confidence (CNN)", "1 − largest class probability", "Strange signals make the network unsure"),
        ("Energy", "−T × log Σ exp(z<sub>i</sub> / T)", "Uses all logits. T is the **temperature**, which softens or sharpens them"), ("Mahalanobis distance", "Distance to the nearest class centre, adjusted for spread", "Strange signals land far from every known group"),
        ("Prototype distance", "Straight-line distance to the nearest class centre", "A simpler version of the same idea"), ("Pair score", "The larger of two models' ranks", "Either model may notice something strange"), ("Pattern misfit", "Error left after fitting the named type's constellation", "A wrong name leaves a bad fit")], (27, 38, 35), "Every anomaly score in the project.")
    g.p("**Mahalanobis distance** needs a **covariance matrix**, which describes how the embedding numbers vary together. **Shrinkage** blends it with a simpler matrix so it stays reliable when there are few examples.")
    g.h2("Setting the cutoff: calibration")
    g.p("The cutoff comes only from known signals kept aside for this purpose. For a 10% false-alarm target, the scores of the known calibration signals are sorted and the cutoff is placed so that about 10% lie above it. This point is the 90th **percentile**, or 0.9 **quantile**. No unknown signal is used.")
    g.figure_of("cutoff.png", "Actual scores for clean signals that the final models named 16QAM. Left: a cutoff splits the signals into accepted and flagged. Right: the ROC curve shows every possible cutoff at once.")
    g.h2("One cutoff is not enough")
    g.p("Noise changes every score. With one cutoff for all noise levels, noisy known signals push the cutoff so high that clean unknown signals slip under it. The project therefore tried cutoffs that depend on the noise level. The website offers three choices:")
    g.table(("Calibration mode", "How it works", "Usable in real life?"), [
        ("Global", "One cutoff for everything", "Yes"), ("Nominal SNR (called `oracle` in the code)", "One cutoff per noise level, using the true level from the simulator", "No. It shows the best case."), ("Estimated SNR", "One cutoff per noise level, using the level the system estimates", "Yes")], (32, 46, 22))
    g.p("If a noise level has too few calibration signals, or the estimate is missing or out of range, the system uses the global cutoff instead. This is called a **fallback**, and the website shows when it happens.")
    g.h2("Comparing like with like")
    g.p("The final detector goes further. It compares each signal only with known signals that have the same noise level, similar echoes and the same named type. The effect is large. In Figure "
        f"{g.figure}, one cutoff catches 21% of the 64QAM signals. With the same signals and the same misfit scores, comparing like with like catches 64%, while false alarms go from 9% to 11%.")
    g.h2("How results are measured")
    g.table(("Measure", "Meaning", "Good value"), [
        ("Recall (caught)", "Share of unknown signals that were flagged", "High"), ("False-positive rate, FPR (false alarms)", "Share of known signals that were wrongly flagged", "Near the target, 10%"), ("Precision", "Share of flagged signals that really were unknown", "High"),
        ("F1", "One number that balances precision and recall", "High"), ("AUROC", "Chance that a random unknown signal scores higher than a random known one. It does not depend on the cutoff.", "1.0 is perfect and 0.5 is guessing"), ("Average precision (AUPRC)", "Precision averaged over all levels of recall", "High. Guessing gives the share of unknowns."),
        ("Known-class accuracy", "Share of known signals given the right name", "High. Guessing gives 33%."), ("Macro F1", "F1 for each known type, then averaged", "High"), ("OSCR", "Rewards naming known signals correctly while refusing unknown ones", "High"), ("Confusion matrix", "Table of true type against named type", "Large values on the diagonal"),
        ("Reference MSE", "How far a rebuilt signal is from the clean one", "Low")], (30, 47, 23), "Every measure used in the project.")


def detector(g):
    g.h1("The final detector, step by step")
    g.p("This is the project's best system. The repository calls it the **pattern-misfit detector**, or V9. The code is in `packages/rf_core/pattern_fit.py`.")
    g.figure_of("detector.png", "The final detector. Blue boxes are the new parts.")
    g.h3("Step 1. Name the type")
    g.p("Two SpectraNet models look at the signal. One sees only the raw samples. The other also gets the 19 symbol-strength numbers. Their probabilities are averaged, and the most likely known type becomes the working name.")
    g.h3("Step 2. Recover the symbols")
    g.p("The matched filter cleans up the pulse shape. The detector then tries all four timing positions and keeps the one with the most power. These are the **plain symbols**.")
    g.h3("Step 3. Undo the echoes")
    g.p("Adding echoes together makes a signal look more like random noise. The detector searches for a short filter that makes the output look **least** like noise. The measure it uses is **kurtosis**, which is lowest for regular patterns such as constellations. "
        "It is **blind** correction: nobody tells it what the echoes were or which type was sent. It removes carrier drift first, uses six filter values half a symbol apart, tries four starting points and refines each one ten times.")
    g.figure_of("echo-correction.png", "Two simulated signals with strong echoes at 18 dB. Orange crosses are the 16QAM pattern. After correction the 16QAM points gather around the crosses. The 64QAM points still do not fit.")
    g.h3("Step 4. Measure the misfit")
    g.p("The detector turns and scales the symbols to line up with the named type's constellation, then measures the average squared distance to the nearest ideal point:")
    g.formula("misfit = average of |symbol − nearest ideal point|<super>2</super>, using the best scale")
    g.p("It does this for the plain and the corrected symbols and keeps the smaller misfit, because correction can slightly hurt a signal that had no echoes.")
    g.h3("Step 5. Judge the conditions")
    g.bullets("**Noise level:** the signal fills only part of the frequency range, so the power outside that part must be noise. Comparing the two gives the estimated SNR.", "**Echo strength:** echoes boost some frequencies and weaken others. The detector measures how uneven the signal's spectrum is after removing the known pulse shape.")
    g.h3("Step 6. Compare with similar known signals")
    g.p("The misfit is turned into a **rank**: the share of known calibration signals with the same noise level, echo strength (weak, medium or strong) and named type that fit at least as well. A rank of 0.95 means the signal fits worse than, or the same as, 95% of comparable known signals. "
        "If a group has fewer than 40 calibration signals, a broader group is used.")
    g.h3("Step 7. Decide")
    g.p("If the rank is above the cutoff for that noise level, the answer is **unknown**. Otherwise the answer is the named type.")
    g.h2("Worked example")
    g.p("These four signals went through the real detector. They come from the final test set, at 18 dB. The first three are the first Rician signals of their type. The fourth was picked because it shows a mistake.")
    rows = []
    for e in g.example:
        right = e["flagged"] == (e["true"] not in ("BPSK", "QPSK", "16QAM"))
        rows.append((f"**{e['true']}**", e["channel"].capitalize(), f"{e['named']} ({100*max(e['probabilities']):.0f}%)", f"{e['misfit_plain']:.3f}", f"{e['misfit_corrected']:.3f}", f"{e['rank']:.2f}", f"{e['cutoff']:.2f}",
                     ("Unknown" if e["flagged"] else "Accepted")+(", correct" if right else ", **missed**")))
    g.table(("True type", "Channel", "Named as", "Misfit, plain", "Misfit, corrected", "Rank", "Cutoff", "Decision"), rows, (12, 12, 16, 11, 13, 9, 10, 17), "Four signals through the final detector.")
    g.bullets("**16QAM and 64QAM have similar misfits** (0.067 and 0.071), yet only the 64QAM is flagged. It arrived with weaker echoes, so it was compared with known signals that fit much better.", "**8PSK was named QPSK with nearly 100% confidence.** A softmax score would see nothing strange. The pattern check does, because 8 points do not fit a 4-point pattern.",
              "**4PAM under strong echoes was named 16QAM.** The 16QAM grid is dense enough to fit almost anything, so the signal was accepted. This is the detector's main weakness with 4PAM.")
    g.h2("The two-model pair")
    g.p("The previous system, called V8 in the repository, uses the same two networks without the pattern check. Each model's softmax score becomes a rank among known signals at the same noise level, and the larger rank is the final score. The next chapter uses it as the comparison.")


def results(g):
    g.h1("Results")
    g.h2("The final test")
    g.p("The final detector and the two-model pair were compared on 24,192 new signals from three seeds. The code, the seeds and the pass rules were saved before any of these signals existed.")
    g.figure_of("results-by-type.png", "Share of signals flagged as unknown, over all noise levels. High is good for the four unknown types. For known signals the target is 10%.")
    g.table(("", "Two-model pair", "Pattern detector", "Change (95% range)"), [
        ("64QAM caught", "13.1%", "**39.4%**", "+26.3 points (+24.2 to +28.4)"), ("8PSK and 16PSK caught", "9.6%", "**46.7%**", "+37.2 points (+35.5 to +38.9)"), ("4PAM caught", "**63.3%**", "59.4%", "−3.9 points (−5.8 to −2.0)"),
        ("Known signals wrongly flagged", "9.6%", "10.0%", "+0.4 points (−0.5 to +1.4)"), ("AUROC, known against 64QAM and 4PAM", "0.762", "0.752", "About the same"), ("Known-class accuracy", "80.5%", "80.5%", "The same models name the type")], (34, 18, 18, 30), "Main results.")
    g.p("None of the four unknown types was used in training. However, 64QAM and 4PAM have close relatives among the training extras (32QAM and 8PAM), and 8PSK and 16PSK do not. That makes 8PSK and 16PSK the stricter test.")
    g.h2("The effect of noise")
    g.p("Nearly all of the gain comes at 6 dB and above. At 0 dB and below, the detector catches only 13% of 64QAM, close to its false-alarm rate. This is also why AUROC, which covers every noise level, did not improve.")
    g.figure_of("results-by-snr.png", "Share flagged at each noise level.")
    g.h2("The effect of echoes")
    g.table(("Channel, 6 dB and above", "64QAM caught", "4PAM caught", "8PSK, 16PSK caught", "Known wrongly flagged"), [
        ("AWGN (no echoes)", "23.8% → **85.2%**", "96.2% → **99.8%**", "0.0% → **99.4%**", "2.7% → **1.3%**"), ("Rician (mild)", "13.5% → **65.6%**", "**94.3%** → 92.7%", "2.2% → **87.0%**", "**5.5%** → 12.2%"), ("Rayleigh (strong)", "15.5% → **46.4%**", "**92.5%** → 68.9%", "28.0% → **59.3%**", "19.4% → **16.2%**")],
        (24, 19, 19, 19, 19), "Two-model pair → pattern detector. The better value is in bold.")
    g.h2("The pass rules")
    g.table(("Rule set in advance", "Needed", "Result", "Passed?"), [
        ("Catch more 64QAM and 4PAM together", "Low end of range above 0", "+9.8 points", "Yes"), ("Catch more 64QAM", "Low end above 10 points", "+24.2 points", "Yes"), ("Catch more 8PSK and 16PSK", "Low end above 10 points", "+35.5 points", "Yes"), ("Keep 4PAM", "Lose at most 5 points", "−3.9 points", "Yes"),
        ("False alarms overall", "At most 12%", "10.0%", "Yes"), ("False alarms in each channel, clean signals", "At most 15%", "**16.2% under Rayleigh**", "**No**")], (36, 27, 24, 13), "The locked rules. All six were needed to pass.")
    g.note("The honest summary.", "The detector failed its final test because of false alarms under strong echoes, even though it did better there than the pair. The limit was not changed afterwards. The gains on 64QAM, 8PSK and 16PSK are large and clear.", warm=True)
    g.h2("What can and cannot be claimed")
    g.table(("Supported by the evidence", "Not supported"), [
        ("In simulated signals, it catches far more 64QAM, 8PSK and 16PSK than the pair at about the same overall false-alarm rate.", "That it was confirmed. It missed one of its six rules."), ("It can catch types that have no close relative among the training extras. Two were tested.", "That it catches any unknown type."),
        ("With no echoes at 6 dB and above, it catches 85% to 100% of each unknown type.", "That it works in heavy noise."), ("Undoing echoes and comparing like with like both matter.", "That it works on real recordings or on RadioML.")], (50, 50))


def history(g):
    g.h1("How the project got here")
    g.p("The repository has nine numbered versions. Each number marks one round of experiments. They fit into four stages.")
    g.table(("Stage", "Versions", "What was tried", "What was learned"), [
        ("**1. First attempts**", "V1, V2", "AE and DAE rebuilding error, simple classifiers, three cutoff modes, five other scores", "Rebuilding error does not detect unknown types (AUROC about 0.50). Mahalanobis distance was the best early score (0.59)."),
        ("**2. Stronger models**", "V3 to V6", "SpectraNet, hybrid and contrastive models on a free Kaggle GPU, repeat seeds, RadioML tests, and a small model using measured features", "SpectraNet-V3 did best on RadioML (AUROC about 0.73 to 0.76). Cutoffs did not carry over from one dataset to another. The feature model passed its simulated test but flagged over 95% of noise-free known signals."),
        ("**3. Robustness test**", "V7", "Training the feature model on a balanced mix of channel conditions", "False alarms on noise-free signals fell from about 97% to 14%. One unseen channel stayed at 37% to 39%, so the test failed."),
        ("**4. Final system**", "V8, V9", "Fresh training data, outlier exposure, longer windows, a cutoff per noise level, two models together, then echo correction with the pattern check", "The two-model pair gave a small gain and passed its test. The pattern detector gave a large gain and missed one rule of six.")], (17, 11, 35, 37), "The project in four stages.")
    g.note("Do not compare numbers across stages.", "Each stage used different signals, window lengths and unknown types. Only results from the same test can be compared directly.")
    g.h2("Ideas that did not work")
    g.p("These are results too. They explain why the final design looks the way it does.")
    g.bullets("**A better classifier did not improve unknown detection by itself.** Fresh data raised accuracy from 50% to 75%, while the softmax AUROC fell from 0.61 to 0.49.", "**Longer windows alone did not reveal 64QAM.** The network called every clean 64QAM signal 16QAM, at both lengths.",
              "**The matched filter alone did not help the network.** A network trained directly on 16QAM against 64QAM did slightly worse with filtered input.", "**Unrelated extra types did not help.** Training with 8PSK and 16PSK as the extra types left AUROC at 0.48.", "**The older measured features did not add anything** once symbol strengths were included.")
    g.h2("The two-model pair's own test")
    g.p("On its three seeds (8,640 signals), the pair caught 40.5% of 64QAM and 4PAM signals against 37.7% for one model, with 10.7% false alarms. The gain was 2.9 points, with a 95% range of 1.7 to 4.0. It passed all four of its rules.")


def honesty(g):
    g.h1("How the results are kept fair")
    g.p("It is easy to fool yourself in machine learning by trying many ideas and reporting the luckiest one. The project uses these safeguards.")
    g.table(("Safeguard", "What it means"), [
        ("Development and confirmation", "Ideas are tried on development seeds. The chosen design is then tested once on new seeds that influenced nothing."), ("Rules set in advance", "The pass rules are written down before the test signals exist. They are not changed after seeing the result."),
        ("Locked code", "The runner records a checksum of every important file and stops if one changes during the test."), ("Known-only cutoffs", "Unknown signals are never used to set a cutoff."), ("Source groups", "All noisy copies of one signal stay in one part of the data."),
        ("Several seeds", "A **seed** fixes the random numbers, so a run can be repeated exactly. Using several seeds shows whether a result was luck."), ("95% ranges", "A **bootstrap** redraws whole source groups many times to show how much a result could move by chance."),
        ("Paired comparison", "Both detectors see exactly the same signals, so differences come from the detectors."), ("Failed results are kept", "V7 and V9 failed their tests, and both reports say so at the top.")], (27, 73))
    g.p("A **95% range** (confidence interval) that stays above zero means the gain is unlikely to be luck in the choice of test signals. These ranges do not cover the extra variation from training the networks again.")
    g.h2("Checksums and provenance")
    g.p("A **checksum** is a short fingerprint of a file. This project uses **SHA-256**. If even one byte changes, the fingerprint changes. **Provenance** is the record of where a result came from: the data, the code version, the settings and the library versions. Every run stores this in a **manifest** file, and the website shows it in the Provenance window.")
    g.h2("Automatic checks")
    g.p("Every push to GitHub runs the 109 Python tests, checks the website's code for type errors, builds the website and runs five tests in a real browser. The browser tests cover the demo, a full train-to-report workflow, the confirmation study, recovery from a lost connection, and the network explorer.")


def website(g):
    g.h1("The website: every page and feature")
    g.p("The website has two parts. The **public demo** needs no account or server. It runs small trained models inside your browser. The **private workspace** connects to the backend, where you can train models, import data and save work. Both use the first-stage models (AE, DAE and the simple classifiers), not the final detector.")
    g.figure_of("screen-landing.jpg", "The landing page. The signal monitor draws a QPSK example from the pilot.", .82)
    g.h2("Features on every page")
    g.bullets("**Sidebar:** links grouped into Workspace, Artifacts and Resources. The demo also has a Research group. The bottom link switches between the demo and the private workspace.", "**Quick jump:** press Ctrl+K, type part of a page name and go straight there.", "**Light and dark theme:** the choice is remembered in your browser.",
              "**Phone layout:** on narrow screens the sidebar becomes a menu button.", "**Accessibility:** menus and pop-ups work from the keyboard, there is a skip-to-content link, and animations stop if your system asks for reduced motion.", "**Chart tools:** every chart can be enlarged or downloaded, and its values can be opened as a table under **Data details**.",
              "**Provenance button:** shows the dataset fingerprint, model version, settings and library versions behind what you see.")
    g.figure_of("screen-palette.jpg", "Quick jump, opened with Ctrl+K.", .66)
    g.h2("Overview")
    g.p("The starting page. In the private workspace it lists recent runs with their state and shows the newest result chart. In the demo it summarises the bundled pilot result.")
    g.h2("Signal Explorer")
    g.p("For looking at signals without running a detector.")
    g.bullets("**Filters:** choose a modulation type and a noise level.", "**Three views:** *Time series* shows I and Q over time. *I/Q scatter* shows every sample as a point, before any symbol recovery. *Spectrum* shows power at each frequency.", "**Sample details:** type, nominal and realized SNR, source group and sample ID.",
              "**Previous and next buttons,** and pages of 60 signals in the private workspace.", "**Raw I/Q:** download the signal's numbers as a CSV file.")
    g.figure_of("screen-signals.jpg", "Signal Explorer with the spectrum view open.", .82)
    g.h2("Detection Lab")
    g.p("The main page. Choose a signal and a detector, and see the decision and the reason for it.")
    g.figure_of("screen-detection.jpg", "Detection Lab. The score 0.174 is above the cutoff 0.165, so this signal is flagged. It is really a QPSK signal, a known type, so this is a false alarm.")
    g.h3("Choosing what to test")
    g.bullets("**Signal sample:** pick one of the stored signals.", "**Detector bundle:** a model together with its cutoff method, such as *DAE / Estimated SNR*. The bundled demo has AE and DAE with three calibration modes each. A workspace run adds CNN, and energy, Mahalanobis and prototype scores if you asked for them.",
              "**Show or hide** I, Q, the rebuilt signal and the clean reference.")
    g.h3("The decision inspector")
    g.table(("Item", "Meaning"), [
        ("Suspected unknown modulation", "The score is above the cutoff."), ("Consistent with known classes", "The score is not above the cutoff. The classifier's named type is shown."), ("Anomaly score and active threshold", "The two numbers being compared, with a bar showing how close they are."), ("Nominal, realized and estimated SNR", "The three noise values explained in Chapter 2."),
        ("Calibration source and bin", "Which noise value was used, and which cutoff group it fell into."), ("Fallback reason", "Shown when the global cutoff had to be used."), ("Detector version", "Which trained run the model came from."), ("Inference time", "How long the model took to answer.")], (36, 64))
    g.h3("Noise playground")
    g.p("Takes the clean version of the chosen signal and adds new noise. Move the **Target SNR** slider from −12 to 18 dB and watch the score and decision change. **Reseed** draws different noise at the same level. **Use saved sample** goes back to the stored signal.")
    g.h3("Explore a different threshold")
    g.p("Move the cutoff to see how the decision would change. This is only for exploring: the saved cutoff is not changed, and **Reset to calibrated result** restores it.")
    g.figure_of("screen-simulation.jpg", "The noise playground at −7 dB with the I/Q scatter view. The same signal is now accepted, because its cutoff belongs to the −6 dB group. The classifier also names it 16QAM, which is wrong: noise this strong hides the type.", .78)
    g.h3("Saving and batches (private workspace)")
    g.bullets("**Save analysis:** stores the signal, score, cutoff, decision and model version as a permanent record. A changed threshold is saved as an *exploration*, next to the original decision.", "**Saved analyses:** a table of past records. Opening one shows it exactly as saved and lets you export it as JSON.",
              "**Upload sample JSON:** test your own signal. The file holds an `iq` field with 2 rows of 128 numbers and must be under 100 KB.", "**Batch inference:** run one detector on up to 24 signals and download the results as CSV or JSON.")
    g.figure_of("screen-saved.jpg", "Saved analyses and batch inference in the private workspace.", .82)
    g.h2("Experiments")
    g.p("In the private workspace this page trains new models. Fill in the form, review the settings, then launch.")
    g.figure_of("screen-experiments.jpg", "The experiment form.", .86)
    g.table(("Setting", "Allowed values", "Meaning"), [
        ("Dataset version", "Generated, or an imported dataset", "Where the signals come from"), ("Held-out class", "Any supported type", "The unknown type. It is used only in the final test."), ("Known modulation classes", "Any supported types except the held-out one", "The types to learn"), ("Seed", "Any whole number from 0", "Makes the run repeatable"),
        ("Nominal FPR target", "2% to 25%", "The false-alarm rate to aim for"), ("Epochs per model", "2 to 40", "Training passes for each model"), ("Sources per class", "80 to 600", "Signals generated per type, before noise copies"), ("Classifier", "1D CNN, residual CNN or MLP", "The model that names the type"),
        ("Reconstruction architecture", "Historical, bottleneck or residual bottleneck", "The AE and DAE design"), ("Latent width or bottleneck", "8 to 64, or 16, 32, 64, 128", "How tightly the signal is squeezed"), ("Energy and embedding scores", "On or off", "Adds energy, Mahalanobis and prototype scores"),
        ("Energy temperature", "0.05 to 20", "Softens or sharpens the energy score"), ("Covariance shrinkage", "Above 0, up to 1", "Steadies the Mahalanobis score"), ("Spectral loss weight", "0 to 1", "How much the DAE cares about matching frequencies"), ("Nominal SNR levels", "At least 3 of the 6", "The noise levels to include")], (28, 34, 38), "Experiment settings.")
    g.p("After launching you get:")
    g.bullets("**A live run timeline** showing each step, epoch and validation loss as it happens.", "**Cancel and retry** buttons. Cancelling stops at the next safe point, and a retry is stored as a new run.", "**Experiment history** with the state of every run.", "**Compare two runs,** with a list of any settings that differ, so you do not compare unlike things by accident.")
    g.figure_of("screen-timeline.jpg", "Experiment history and the timeline of a finished run. This small run took 33 seconds.", .78)
    g.h3("Reading a result")
    g.bullets("**Detection across nominal SNR:** unknown recall and false-positive rate at each noise level, with the target as a dashed line. A second detector can be added for comparison.", "**Summary cards:** recall, false-positive rate and AUROC with 95% ranges.", "**Per-SNR and per-class tables,** plus precision, F1, average precision and reference MSE. A dash means the value cannot be calculated, and the reason is given.",
              "**Calibration snapshot:** the cutoff for each noise level, how many calibration signals it used, and any fallback.")
    g.figure_of("screen-results.jpg", "The pilot result in the demo. Recall stays close to the false-alarm rate, which is what guessing looks like.", .8)
    g.h2("Datasets")
    g.p("Import your own signals as an `.npy` or `.npz` file with the shape [N, 2, 128]: N signals, 2 rows (I and Q) and 128 samples. An optional JSON **manifest** gives each signal's type, noise level, source group and split. The page also lists the exact data used by every finished run.")
    g.bullets("**Limits:** 32 MiB and 10,000 signals per file.", "**Checks:** number type, shape, no missing or infinite values, no silent windows, unique IDs, and no source group in two splits. Python objects inside files are refused, because they could run code.", "**After import** the dataset is frozen and gets a SHA-256 fingerprint.",
              "**Training on imported data** also needs clean reference signals and source groups in all four splits.")
    g.figure_of(["screen-datasets.jpg", "screen-reports.jpg"], "Left: importing a dataset. Right: exporting a report.")
    g.h2("Detector Models")
    g.p("Lists every trained detector from finished runs. **Load** opens one in Detection Lab. **Set active** makes it the default for the whole workspace. Models cannot be edited after training.")
    g.h2("Reports")
    g.p("Turns a finished run into downloadable files: **CSV** for spreadsheets, **JSON** with every value, and a **PDF** with charts and tables. All three use the same saved numbers as the website.")
    g.h2("Settings")
    g.bullets("**Workspace access:** switch workspace, see members and add or change their roles.", "**Service readiness:** checks the database, storage and job queue.", "**Compute limits:** the largest allowed run, upload and batch.", "**Sign out,** when real accounts are in use.")
    g.figure_of(["screen-models.jpg", "screen-settings.jpg"], "Left: detector models. Right: settings.")
    g.table(("Role", "Can do"), [("Viewer", "See runs, signals, models, results and reports, and run a detector on one signal"), ("Editor", "Everything a viewer can, plus launch, cancel and retry runs, import data, save analyses, run batches, make reports and set the active model"), ("Owner", "Everything an editor can, plus manage members")], (16, 84))
    g.h2("Methodology")
    g.p("A short public page that explains the signals, splits, models, calibration, measures and limits of the pilot.")
    g.h2("Confirmation Study")
    g.p("Shows the stage 1 study: nine training runs (three unknown types × three seeds) and nine detector settings. You can choose the held-out type, seed and detector, compare two detectors on the same signals with 95% ranges, and download the results as CSV, JSON or PDF. It is the clearest evidence that rebuilding error does not detect unknown types.")
    g.figure_of("screen-study.jpg", "The confirmation study. All three methods have an average AUROC near 0.50.", .8)
    g.h2("Neural Network Explorer")
    g.bullets("**Model comparison:** six scores side by side, with a chart by noise level.", "**SpectraNet attribution:** integrated gradients for one BPSK signal, showing which samples mattered.", "**Activation and gradient:** move a slider to see what ReLU and tanh do to a number, and what the slope is there.")
    g.figure_of(["screen-research.jpg", "screen-research2.jpg"], "The Neural Network Explorer: score comparison on the left, attribution and activation tools on the right.")


def backend(g):
    g.h1("Behind the website")
    g.figure_of("architecture.png", "The parts of the application and how they talk to each other.")
    g.table(("Part", "Technology", "Job"), [
        ("Web pages", "Next.js 16, React 19, TypeScript, Tailwind CSS, Plotly", "Everything you see. Built as plain files that any web server can host."), ("Browser models", "TypeScript code in `components/pilot.ts`", "Runs the pilot's neural networks in the browser"), ("API", "Python, FastAPI, Pydantic", "Checks who you are, checks inputs, reads and writes data"),
        ("Database", "SQLite on one computer, PostgreSQL in Docker", "Runs, events, members, datasets and saved analyses"), ("Database access", "SQLAlchemy and Alembic", "Runs queries, and updates the table layout safely"), ("Job queue", "A local loop, or Celery with Redis", "Runs long jobs outside the API"), ("File storage", "A folder, or a private S3 bucket", "Models, signals and reports"),
        ("Accounts", "A built-in local user, or Supabase", "Sign-in"), ("Science code", "PyTorch, NumPy, SciPy, scikit-learn", "Signals, networks and scores"), ("Reports", "Matplotlib and ReportLab", "Charts and PDF files"), ("Packaging", "Docker Compose and Nginx", "Starts the whole system with one command")], (19, 38, 43), "The technology used.")
    g.h2("Life of a training job")
    g.steps("You press **Launch experiment**. The API checks your role, the settings, and that fewer than three jobs are active.", "In **one database transaction** it saves the run, its first event and a note in the **outbox** table. Either all three are saved or none are, so a job cannot get lost.",
            "The **dispatcher** reads the outbox and hands the job to a worker.", "The worker claims the job with a **lease** that lasts 90 seconds and is renewed as it works. If the worker crashes, the lease runs out and the job is tried once more.",
            "The worker makes the signals, trains the AE, DAE, SNR estimator and classifier, sets the cutoffs, and only then opens the test signals.", "Files are written to a private folder for that attempt. The run is marked **succeeded** only after every file is stored with its checksum.", "Your page shows progress live through **server-sent events**. If that connection drops, it checks every few seconds instead.")
    g.figure_of("job-states.png", "The states a job can be in.", .9)
    g.h2("Files saved by a run")
    g.table(("File", "Contents"), [
        ("`manifest.json`", "Settings, versions, counts and the checksum of every other file"), ("`dataset.npz`, `samples.json`, `splits.json`", "The signals, their labels and which part each belongs to"), ("`AE.pt`, `DAE.pt`, `classifier.pt`, `snr.pt`", "Trained network weights"), ("`embedding.json`", "Class centres and covariance, when embedding scores are on"),
        ("`calibration.json`", "Every cutoff"), ("`training.json`", "Loss at every epoch"), ("`evaluation.json`, `scores.json`", "Summary results, and the score of every test signal"), ("`signal-quality.json`", "Denoising quality, for some settings"), ("`publication.json`", "Marks the set as complete")], (42, 58))
    g.h2("Database tables")
    g.table(("Table", "Holds"), [("`workspaces`", "Each research space"), ("`memberships`", "Who belongs to a workspace, and their role"), ("`runs`", "Every experiment, batch and report job, with its state and settings"), ("`run_events`", "The timeline of each run"), ("`attempts`", "Each time a worker tried a job"),
        ("`outbox`", "Jobs waiting to be handed to a worker"), ("`datasets`", "Imported data and its details"), ("`analyses`", "Saved decisions"), ("`workspace_preferences`", "The active detector")], (30, 70))
    g.h2("The API")
    g.p("An **API** is the set of addresses the web pages use to talk to the server. Every address starts with `/api/v1`. Except for the first three, each also starts with `/workspaces/{workspace}`. While the server runs, a clickable list is at `http://127.0.0.1:8000/docs`.")
    g.table(("Method and address", "What it does"), [
        ("GET `/health`", "Is the database reachable?"), ("GET `/ready`", "Are the tables, storage and queue all ready?"), ("GET `/workspaces`", "Workspaces you belong to"), ("GET `/settings`", "Your role, the active model, members and limits"), ("POST `/settings/members`", "Add a member or change a role (owner)"),
        ("POST `/experiments/pilot/runs`", "Launch a training run"), ("GET `/runs`, `/runs/{id}`", "List runs, or read one"), ("GET `/runs/{id}/attempts`", "Worker attempts for a run"), ("POST `/runs/{id}/cancel`, `/runs/{id}/retry`", "Stop a run, or submit it again"), ("GET `/runs/{id}/events`", "Live progress"),
        ("GET `/runs/{id}/metrics`", "Results and cutoffs"), ("GET `/runs/{id}/samples`, `/runs/{id}/samples/{sample}`", "Signals from a run, up to 60 at a time, or one signal"), ("GET and POST `/datasets`", "List datasets, or start an import"), ("POST `/datasets/{id}/finalize`", "Upload the file, check it and freeze it"), ("GET `/datasets/{id}/samples`", "Signals in a dataset"),
        ("GET `/models`", "Trained detectors"), ("POST `/models/active`", "Set the default detector"), ("POST `/models/{bundle}/infer`", "Run a detector on one signal"), ("POST `/models/{bundle}/batches`", "Queue up to 24 signals"), ("GET `/batches/{id}/{kind}`", "Download batch results (csv or json)"), ("GET and POST `/analyses`", "List saved analyses, or save one"),
        ("GET `/analyses/{id}`", "Open a saved analysis"), ("POST `/reports`", "Queue a report"), ("GET `/reports/{id}/{kind}`", "Download a report (csv, json or pdf)")], (48, 52), "Every API address.")
    g.h2("Safety and limits")
    g.bullets("**Workspace isolation:** every request checks membership. Someone outside a workspace gets \"not found\", so they cannot tell that it exists.", "**Sign-in tokens** are checked for signature, issuer, audience and expiry. In production mode the server refuses to start with the built-in local user, without HTTPS sign-in, or without PostgreSQL.",
              "**Repeat protection:** an **idempotency key** makes sure that pressing Launch twice creates only one run.", "**Size limits:** 128 KiB for normal requests and 36 MiB for uploads. The Docker setup also limits each visitor to about 15 requests a second, with short bursts allowed.", "**Job limits:** three active jobs per workspace. With Celery, a job is stopped after 20 minutes.",
              "**Verified files:** a file whose checksum does not match is never used.", "**Tracing:** every response has an `X-Request-ID`, and responses are never cached.", "**Safe spreadsheets:** batch CSV text that a spreadsheet could read as a formula is made harmless.")


def running(g):
    g.h1("Running the project")
    g.h2("What you need")
    g.p("Node.js 24 or newer, Python 3.12, **uv** (installs the Python packages) and Git. **pnpm** installs the website packages. No GPU is needed. The commands below are for Windows PowerShell and are run from the project folder. The README also has macOS and Linux commands.")
    g.h2("First-time setup")
    g.code("""
git clone -b spectralab-v9-pattern-fit https://github.com/asrith413/SpectraLab.git
cd SpectraLab
uv sync --frozen
npx --yes pnpm@11.25.0 install --frozen-lockfile
New-Item -ItemType Directory -Force artifacts | Out-Null""")
    g.h2("Start the server")
    g.p("The first line loads the settings from `.env.example`. The next two create the database and a local user.")
    g.code("""
Get-Content .env.example | ForEach-Object { if ($_ -match '^([A-Za-z0-9_]+)=(.*)$') {
  [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process') } }
uv run alembic upgrade head
uv run python -m services.api.bootstrap
.venv\\Scripts\\python.exe -m uvicorn services.api.app:app --host 127.0.0.1 --port 8000""")
    g.h2("Start the website")
    g.p("In a second PowerShell window:")
    g.code("node scripts/dev.mjs")
    g.table(("Address", "Opens"), [("`http://127.0.0.1:3000/`", "Landing page"), ("`http://127.0.0.1:3000/demo/`", "Public demo. It works without the server."), ("`http://127.0.0.1:3000/app/`", "Private workspace"), ("`http://127.0.0.1:8000/docs`", "API list")], (45, 55))
    g.h2("Five-minute tour")
    g.steps("Open the demo and choose a signal in **Detection Lab**.", "Press **Start simulation** and move the Target SNR slider. Watch the score, the estimated SNR and the decision.", "Open **Confirmation Study** and compare the three methods.", "Open the private workspace and go to **Experiments**. Set 2 epochs and 80 sources, then review and launch.",
            "When it finishes, open **Detection Lab**, run a detector and save the analysis.", "Go to **Reports** and download the PDF.")
    g.h2("Run everything with Docker")
    g.p("**Docker** packages a program with everything it needs. This one command starts the database, queue, dispatcher, worker, API and website:")
    g.code("docker compose up --build")
    g.h2("Repeat the final test")
    g.p("The six trained models are in the repository, so no training is needed. The new folder should give exactly the recorded results.")
    g.code("""
Expand-Archive evidence\\SpectraLab_V8_Models.zip artifacts
uv run python -m scripts.run_v9_confirmation configs/v9-pattern-confirmation.json `
  artifacts/v8-pair-confirmation artifacts/v9-replay""")
    g.p("To train the two-model pair again from the start (about 40 minutes on a 12-thread computer):")
    g.code("uv run python -m scripts.run_v8_pair configs/v8-pair-confirmation.json artifacts/v8-pair-replay")
    g.h2("Run the checks")
    g.code("""
uv run pytest
npx --yes pnpm@11.25.0 typecheck
npx --yes pnpm@11.25.0 build""")
    g.h2("Server settings")
    g.table(("Setting", "Meaning"), [
        ("`SPECTRA_ENV`", "`development` or `production`"), ("`SPECTRA_DEV_IDENTITY`", "`1` signs you in as a built-in local user. Must be off in production."), ("`SPECTRA_DATABASE`", "Database address"), ("`SPECTRA_ARTIFACTS`", "Folder for run files"), ("`SPECTRA_EXECUTOR`", "`local` runs jobs inside the API program. `celery` uses separate workers."),
        ("`SPECTRA_REDIS`", "Queue address, for Celery"), ("`SPECTRA_ORIGINS`", "Website addresses allowed to call the API"), ("`SPECTRA_S3_BUCKET`, `SPECTRA_S3_ENDPOINT`", "Use S3 storage instead of a folder"), ("`SPECTRA_SUPABASE_URL`, `SPECTRA_AUTH_AUDIENCE`", "Real sign-in"), ("`NEXT_PUBLIC_SPECTRA_API`", "API address used by the website")], (42, 58))


def repository(g):
    g.h1("What is in the repository")
    g.table(("Folder or file", "Contents"), [
        ("`app/`, `components/`", "Website pages and their parts"), ("`public/`", "Bundled demo data: `pilot/`, `study/` and `research/`"), ("`packages/rf_core/`", "All of the signal and model code"), ("`packages/api_client/`", "A description of the API, used to generate the website's types"), ("`services/api/`, `services/worker/`", "The server and the job worker"),
        ("`scripts/`", "Programs that run the experiments"), ("`configs/`", "The exact settings of every experiment"), ("`docs/`", "Reports for every version, notes and this guide"), ("`docs/benchmarks/`", "Saved result tables"), ("`evidence/`", "Zipped evidence for V6 and V7, and the trained V8 models"), ("`paper/`", "Draft research paper"),
        ("`notebooks/`", "Kaggle and Colab notebooks for the GPU runs"), ("`tests/`", "Automatic tests"), ("`infra/`, `compose.yaml`", "Docker, Nginx and database setup"), ("`.github/workflows/`", "The automatic checks on GitHub")], (36, 64))
    g.h2("The science code, file by file")
    g.table(("File in `packages/rf_core/`", "What it does"), [
        ("`core.py`", "Pilot simulator, normalisation, AE, DAE, CNN, training, calibration, measures and inference for the website"), ("`models.py`", "Residual CNN, MLP and bottleneck autoencoders"), ("`open_set.py`", "Energy, Mahalanobis and prototype scores"), ("`spectranet.py`", "SpectraNet and the contrastive loss"), ("`hybrid.py`", "Measured features and Hybrid SpectraNet"),
        ("`research_models.py`", "SpectraNet-V3, and the switch that picks a model"), ("`research_data.py`", "The simulator with echoes, and fresh training signals"), ("`research_fit.py`", "Training loop, outlier exposure and restart after interruption"), ("`offline_research.py`", "Runs one complete research training"), ("`noise_cutoff.py`", "Noise estimate and cutoffs per noise level"),
        ("`model_pair.py`", "The two-model pair"), ("`pattern_fit.py`", "The final detector"), ("`explain.py`", "Integrated gradients"), ("`classifier_benchmark.py`", "Accuracy and confusion matrices for the simple classifiers"), ("`study.py`, `study_report.py`", "Locked studies and their reports")], (36, 64))


def limits(g):
    g.h1("Limits and future work")
    g.h2("Limits")
    g.bullets("**Simulated signals only.** The final detector has not been tested on real recordings or on RadioML.", "**It relies on the simulator's settings:** pulse shape, 4 samples per symbol, bandwidth and a small carrier offset. The code would need changes before it could run on other data.", "**Strong echoes still cause false alarms.** This is why it missed one of its rules.",
              "**Heavy noise defeats it.** At 0 dB and below it is close to guessing.", "**It is weaker on 4PAM than the two-model pair,** mainly under strong echoes.", "**Four unknown types were tested.** Others, such as GMSK or 256QAM, might behave differently.", "**Its speed was not measured.** It needs two networks and an echo search for each signal.", "**It is not on the website yet.**")
    g.h2("Future work")
    g.table(("Idea", "What it would add"), [
        ("Reduce false alarms under strong echoes", "Could bring the detector within all of its rules, tested on new seeds"), ("Test more unknown types", "Shows how far it generalises. This is quick and needs no training."), ("Remove the simulator assumptions", "Needed before any outside dataset can be used"), ("Test on RadioML 2018", "Signals made by someone else, with longer windows"),
        ("Record real signals with software-defined radios", "The strongest evidence that it works in practice"), ("Try larger networks on a GPU", "Might name types better, especially in noise"), ("Add the final detector to the website", "Lets people try the best system")], (42, 58))


GLOSSARY = {
    "Accuracy": "Share of signals given the right name. In this guide it covers known types only.",
    "Activation function": "A bend applied after a layer so a network can learn more than straight-line rules. Examples: ReLU, GELU, tanh, sigmoid.",
    "AdamW": "The optimizer used here. It adapts the step size for each weight and applies weight decay.",
    "Alembic": "Tool that updates the database's table layout in controlled steps, called migrations.",
    "Anomaly score": "One number saying how strange a signal looks. Higher means stranger.",
    "API": "The set of web addresses that programs use to talk to a server.",
    "Artifact": "A file produced by a run, such as a trained model or a report.",
    "Attention": "A way for a network to give more weight to useful parts of its input. SpectraNet's two gates are a simple form.",
    "AUPRC": "Area under the precision-recall curve. Reported here as average precision.",
    "AUROC": "Chance that a random unknown signal scores higher than a random known one. 1.0 is perfect and 0.5 is guessing.",
    "Autoencoder (AE)": "Network that squeezes a signal down and rebuilds it.",
    "AWGN": "Additive white Gaussian noise: random noise spread equally over all frequencies.",
    "Backpropagation": "The method that works out how each weight affected the error.",
    "Bandwidth": "The range of frequencies a signal uses.",
    "Baseband": "A signal after its carrier frequency has been removed.",
    "Baseline": "A simpler method used for comparison.",
    "Batch": "A small group of signals processed together. On the website, also a set of up to 24 signals sent to a detector.",
    "Batch normalisation": "Rescales values inside a network using the current batch, to keep training stable.",
    "Bias": "A number added inside a neuron. It shifts the result.",
    "Blind": "Done without being told the answer. Blind echo correction is not told the echoes or the signal type.",
    "Bootstrap": "Redrawing the data many times at random to see how much a result could move by chance.",
    "Bottleneck": "The narrow middle of an autoencoder.",
    "BPSK": "Binary phase-shift keying. Two opposite points, one bit per symbol.",
    "C40, C42": "Fourth-order cumulants. Standard clues for telling modulation types apart.",
    "Calibration": "Setting the cutoff using known signals kept aside for that purpose.",
    "Carrier frequency": "The high frequency that carries the signal through the air.",
    "Carrier frequency offset": "A small mismatch between transmitter and receiver tuning. It makes the constellation rotate slowly.",
    "Celery": "Python tool that runs jobs on separate worker programs.",
    "Channel (network)": "The output of one filter in a convolution layer.",
    "Channel (radio)": "Everything between the transmitter and the receiver, including echoes and noise.",
    "Checkpoint": "A saved copy of a network's weights.",
    "Checksum": "A short fingerprint of a file. It changes if the file changes.",
    "Class": "One category a classifier can choose. Here, a modulation type.",
    "Clean signal": "In the results, a signal at 6 dB SNR or above. In the simulator, the copy from before noise is added.",
    "Closed-set": "A task where every test signal is one of the trained types.",
    "CNN": "Convolutional neural network. It slides small filters along the input.",
    "Completeness error": "A check on integrated gradients. Near zero means the parts add up correctly.",
    "Confirmation test": "One final test on new data, with the design and pass rules fixed beforehand.",
    "Confusion matrix": "Table of true types against named types.",
    "Constellation": "The set of points a modulation type uses on the I/Q plane.",
    "Contrastive learning": "Training that pulls similar items together and pushes different ones apart.",
    "Convolution": "Sliding a small filter along a signal to find a pattern wherever it appears.",
    "Cosine schedule": "Lowers the learning rate smoothly, following a cosine curve.",
    "Covariance matrix": "Describes how a set of numbers vary together.",
    "Cross-entropy": "The usual loss for classification. It is large when the right class gets a low probability.",
    "Cumulant": "A statistic that describes a distribution's shape beyond its average and spread.",
    "Cutoff": "The value a score must exceed to be flagged. Also called a threshold.",
    "Data leakage": "When information from the test data reaches training and makes results look better than they are.",
    "Decibel (dB)": "A logarithmic unit for ratios. Every 10 dB is a factor of 10, and 3 dB is about double.",
    "Decoder": "The part of an autoencoder that rebuilds the signal.",
    "Denoising autoencoder (DAE)": "An autoencoder trained to output the clean signal from a noisy one.",
    "Detector bundle": "On the website, a model together with its cutoff method.",
    "Development seeds": "Data used while designing the method. Results on it can be too optimistic.",
    "Dispatcher": "The program that hands waiting jobs to a worker.",
    "Docker": "Packages a program with everything it needs, so it runs the same way on any computer.",
    "Doppler shift": "A change in frequency caused by movement.",
    "Dropout": "Switching off random neurons during training to reduce overfitting.",
    "Echo correction": "Undoing the overlap caused by echoes. Engineers call it equalization.",
    "Embedding": "The list of numbers a network uses to summarise a signal. SpectraNet uses 64.",
    "Encoder": "The part of an autoencoder that squeezes the signal.",
    "Energy score": "An anomaly score made from all the class logits, not just the largest.",
    "Epoch": "One pass through the training signals.",
    "Estimated SNR": "The noise level worked out from the received signal itself.",
    "F1": "One number that balances precision and recall.",
    "Fading": "Changes in signal strength caused by paths adding together or cancelling.",
    "Fallback": "Using a broader cutoff when there are too few similar calibration signals.",
    "False alarm": "A known signal wrongly flagged as unknown.",
    "False-positive rate (FPR)": "Share of known signals that were wrongly flagged.",
    "FastAPI": "The Python framework used for the server.",
    "Feature": "A measured property used as input to a model.",
    "FFT": "Fast Fourier transform. Splits a signal into its frequencies.",
    "Gain": "How much a signal's strength is multiplied.",
    "GELU": "An activation function similar to ReLU, with a smooth bend.",
    "Global cutoff": "One cutoff used for every signal.",
    "GPU": "A graphics processor. It speeds up neural-network training.",
    "Gradient": "The direction and size of change that would increase the loss. Training moves the other way.",
    "Gradient clipping": "Limiting the size of one update so training stays stable.",
    "Held-out class": "A type kept out of training so it can act as the unknown.",
    "I/Q": "In-phase and quadrature: the two numbers that describe a radio signal at each moment.",
    "I/Q imbalance": "A flaw where the I and Q channels are amplified by different amounts.",
    "Idempotency key": "A label on a request that makes sure repeating it does not create a second job.",
    "Inference": "Using a trained model to get an answer.",
    "Integrated gradients": "A method that shows how much each input sample pushed the network towards its answer.",
    "JSON": "A plain-text format for structured data.",
    "Kernel size": "The width of a convolution filter.",
    "Known type": "A type the network was trained to name: BPSK, QPSK or 16QAM.",
    "Kurtosis": "Describes the shape of a distribution. Regular constellations have low kurtosis, and noise has more.",
    "Latent": "The squeezed description in the middle of an autoencoder.",
    "Learning rate": "The size of each training step.",
    "Lease": "A worker's temporary claim on a job. If it runs out, the worker is assumed lost.",
    "Logit": "A raw class score before softmax.",
    "Loss function": "Measures how wrong a network is. Training makes it smaller.",
    "Macro F1": "F1 worked out for each class and then averaged.",
    "Mahalanobis distance": "Distance from a group's centre, adjusted for how the group is spread out.",
    "Manifest": "A file listing what is in a dataset or run, with settings and checksums.",
    "Matched filter": "A receiver filter with the same shape as the transmitted pulse. It gives the best SNR at the symbol moments.",
    "Misfit": "The average squared distance between a signal's symbols and the nearest ideal points of its named type.",
    "MLP": "Multilayer perceptron: a network of fully connected layers.",
    "Modulation": "The way data is written onto a radio wave.",
    "MSE": "Mean squared error: the average of the squared differences.",
    "Multipath": "A signal arriving by several paths, which creates echoes.",
    "Next.js": "The React framework used to build the website.",
    "Nginx": "Web server used in the Docker setup.",
    "Nominal SNR": "The noise level the simulator was asked to produce.",
    "Normalisation": "Rescaling data to a standard size. Each window here is divided by its RMS.",
    "NPY, NPZ": "NumPy file formats for arrays of numbers.",
    "Open-set": "A task where some test signals are types never seen in training.",
    "Optimizer": "The rule that updates the weights during training.",
    "Oracle": "A best case that uses information not available in real use, such as the true SNR.",
    "OSCR": "Open-set classification rate. Rewards correct names for known signals while refusing unknown ones.",
    "Outbox": "A database table of jobs waiting to be sent. It stops jobs from getting lost.",
    "Outlier exposure": "Showing a network extra unfamiliar types in training and teaching it to be unsure about them.",
    "Out-of-distribution": "Data unlike what a model was trained on.",
    "Overfitting": "Memorising the training data instead of learning a general pattern.",
    "PAM": "Pulse-amplitude modulation. Points lie on a line.",
    "Parameter": "A number the network learns: a weight or a bias.",
    "Pattern-misfit detector": "The project's final detector, called V9 in the repository.",
    "Percentage point": "The plain difference between two percentages. From 13% to 39% is 26 points.",
    "Percentile": "The value below which a given share of the data falls. The 90th percentile has 90% below it.",
    "Phase": "The position within a wave's cycle, shown as an angle on the I/Q plane.",
    "Pilot": "The small first model bundled with the website.",
    "Pooling": "Summarising many positions into one number.",
    "PostgreSQL": "The database used in the Docker and production setups.",
    "Precision": "Share of flagged signals that really were unknown.",
    "Prototype": "The average embedding of one class.",
    "Provenance": "The record of where a result came from.",
    "PSK": "Phase-shift keying. Points lie on a circle.",
    "Pulse shaping": "Smoothing the symbols so the signal uses less bandwidth.",
    "PyTorch": "The Python library used to build and train the networks.",
    "QAM": "Quadrature-amplitude modulation. Points lie on a grid.",
    "QPSK": "Quadrature phase-shift keying. Four points, two bits per symbol.",
    "Quantile": "The same idea as a percentile, written from 0 to 1.",
    "RadioML": "A family of public modulation datasets. The 2016.10a set used here is simulated.",
    "Rank": "Here, the share of comparable known signals that score no higher.",
    "Rayleigh channel": "Echoes with no fixed direct path. The strong-echo case.",
    "React": "The JavaScript library used for the website's interface.",
    "Realized SNR": "The noise level that resulted in one window after random noise was added.",
    "Recall": "Share of unknown signals that were caught.",
    "Reconstruction error": "The difference between a signal and an autoencoder's rebuilt version.",
    "Redis": "A fast in-memory store, used here as the job queue.",
    "Reference signal": "The aligned copy of a simulated signal from before noise was added.",
    "ReLU": "An activation function that turns negative values into zero.",
    "Residual block": "A block whose input is added back to its output.",
    "Rician channel": "A strong direct path plus weaker echoes. The mild-echo case.",
    "RMS": "Root mean square: a measure of average strength.",
    "ROC curve": "Plots unknowns caught against false alarms for every possible cutoff.",
    "Roll-off": "How much extra bandwidth pulse shaping uses. 0.35 here.",
    "RRC filter": "Root-raised-cosine filter, the pulse shape used here.",
    "Run": "One launched job: training, a batch or a report.",
    "S3": "A common type of online file storage.",
    "Sample": "One I/Q pair. On the website, \"signal sample\" means one whole window.",
    "Samples per symbol": "How many samples cover one symbol. 4 here.",
    "Sampling rate": "How many samples are taken each second. 200,000 in the website's simulator.",
    "SDR": "Software-defined radio: hardware that lets a computer send or receive radio signals.",
    "Seed": "A number that fixes the random choices, so a run can be repeated.",
    "Server-sent events": "A way for a server to push live updates to a web page.",
    "SHA-256": "The checksum method used here.",
    "Shrinkage": "Blending a covariance matrix with a simpler one so it is more reliable.",
    "Sigmoid": "Squeezes any number into the range 0 to 1.",
    "SNR": "Signal-to-noise ratio: signal power compared with noise power, in dB.",
    "Softmax": "Turns class scores into positive numbers that add up to 1.",
    "Source group": "All noisy copies made from one simulated signal. They always stay together.",
    "SpectraNet": "The project's own neural network.",
    "Spectrum": "A signal's power at each frequency.",
    "Split": "One part of the data: training, validation, calibration or test.",
    "SQLite": "A small database stored in one file. Used for local runs.",
    "Stride": "How far a filter moves at each step. A stride of 2 halves the length.",
    "Supabase": "An online service that can handle sign-in for this project.",
    "Symbol": "One transmitted point from the constellation.",
    "Symbol strength": "The distance of a symbol from the centre of the I/Q plane.",
    "Symbol timing": "Finding the best moment to read each symbol.",
    "Synthetic data": "Data made by a computer program and not recorded.",
    "Tanh": "Squeezes any number into the range −1 to 1.",
    "Temperature": "A setting that softens or sharpens class scores.",
    "Test set": "Data used only to measure the final result.",
    "Threshold": "Another word for cutoff.",
    "Training set": "Data the network learns from.",
    "Transaction": "A group of database changes that all succeed or all fail together.",
    "Two-model pair": "Two networks used together, flagging when either finds a signal unusual. Called V8 in the repository.",
    "TypeScript": "JavaScript with type checking. Used for the website's code.",
    "Unknown type": "A type the network was never taught to name.",
    "uv, pnpm": "Tools that install the Python and website packages.",
    "Validation set": "Data used to choose the best epoch during training.",
    "Weight": "A number that sets how strongly one input affects a neuron.",
    "Weight decay": "Gently pulling weights towards zero to reduce overfitting.",
    "Whitening": "Rescaling data so its directions are independent and equally strong. Used before echo correction.",
    "Window": "A fixed number of samples treated as one signal.",
    "Worker": "The program that does long jobs, such as training.",
    "Workspace": "A private area on the website with its own members, runs and data.",
}
