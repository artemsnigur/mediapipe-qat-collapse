# Locating the QAT collapse in MediaPipe Model Maker object detectors

**Artem Snigur**, September 2026

---

## Abstract

I investigate a serious accuracy problem that can occur when quantization-aware training
(QAT) is used with the MediaPipe Model Maker object detector. A similar problem was
reported in a recent augmented-reality system for railway pantograph inspection, where
average precision dropped from 0.797 to 0.028 after QAT. The authors suggested that the
problem was caused by properties of their dataset, particularly its small size and class
imbalance.

My experiments show that these dataset properties are not necessary for the failure to
occur. I used the official MediaPipe example with 62 photographs of toy figurines and
observed the same collapse across three random seeds, and on all four supported detector
specifications. Only between 0.2% and 18.5% of the original average precision was retained.

I then tested what was causing the problem. Lowering the learning rate did not help and made
the results worse. The collapse also occurred with a learning rate of zero, when no gradient
update can change the model weights. This points to the step that converts the model to a
QAT graph rather than to the training that follows it.

The result also depends on the version of `tensorflow-model-optimization`. One version
stops with an error, while another finishes without an error but leaves the model unusable.

Post-training quantization (PTQ) does not have the same problem. On the detector
specification used in the previous work, int8 PTQ kept AP@50 at 1.000 and reduced the model
size by 3.1 times. So int8 deployment is possible with this toolchain through PTQ.

---

## 1. Introduction

Phones and AR headsets are used more and more in industrial maintenance. A technician points
the device at a machine, and the application has to recognize its parts in real time. For
that, the object detection model has to be small and fast enough to run on the device.

Quantization is the usual way to make a model smaller. It converts the model weights and
activations from 32-bit floating point numbers to 8-bit integers. The model gets about three
times smaller and runs faster, and it normally loses only one or two points of accuracy.

There are two common ways to do it. Post-training quantization (PTQ) just converts a model
that is already trained. Quantization-aware training (QAT) adds simulated quantization
operations to the model and trains it a bit longer, so the model can get used to the
rounding errors it will see later. QAT is usually expected to work better than PTQ.

Malta et al. [1] observed the opposite. They trained a `MOBILENET_MULTI_AVG_I384` detector on
1770 images of railway pantograph components and got AP 0.797 and AP@50 0.9459. After QAT,
the same model scored AP 0.028 and AP@50 0.111. That is a loss of 96.5% of the
average precision. The authors left the cause open and listed several candidates:
the small dataset, class imbalance, the choice of hyperparameters, and the difficulty of
locating small parts accurately at lower numerical precision. They noted that
further experiments would be needed to tell these causes apart. This study is one of them.

A report on the Google AI Developers Forum [2] points to a different explanation. In
December 2023 a user ran the official MediaPipe object detector guide without changing
anything, on the example dataset of 62 training and 10 validation photographs of toy
figurines. AP fell from 0.883 to 0.0056, and AP@50 from 1.000 to 0.024. A second user saw
the same thing in January 2024. A Google engineer asked for a script to reproduce it, and
the discussion stopped there.

These two datasets have nothing in common, but the failure looks the same in both. That is
where my work starts. I do not propose a new quantization method. I try to find out where
the existing one breaks, and whether anything in the same toolchain still works.

**Research questions.**

- **RQ1.** Does the failure mode depend on the versions of the dependencies?
- **RQ2.** Does the collapse reproduce on the toy dataset, where explanations based on the
  dataset cannot apply?
- **RQ3.** Is the result stable across seeds, and does it affect more than one backbone?
- **RQ4.** Is the QAT learning rate responsible?
- **RQ5.** Where in the pipeline does the damage happen — during QAT training, during
  TFLite conversion, or before either of them?
- **RQ6.** Does post-training quantization behave differently?

---

## 2. Experimental setup

### 2.1 Environment

MediaPipe Model Maker is deprecated and no longer maintained [3]. This means the exact
package versions matter: with a different combination the same code either crashes or
behaves differently. So I treat the working combination as part of the result.

| Component | Version |
|---|---|
| Python | 3.11.16 |
| mediapipe-model-maker | 0.2.1.4 |
| mediapipe | 0.10.14 |
| tensorflow | 2.15.1 |
| tf-keras | 2.15.1 |
| tf-models-official | 2.15.0 |
| tensorflow-model-optimization | 0.7.5 |
| tensorflow-text | 2.15.0 |
| numpy | 1.26.4 |
| setuptools | < 81 |
| Host | Google Colab, Linux x86_64, glibc 2.39, NVIDIA Tesla T4 |

Three of these constraints are not documented anywhere and I found them by trial and error.

First, `mediapipe` has to be from the 0.10 series. Model Maker imports
`mediapipe.tasks.cc`, a generated protobuf package that was moved in mediapipe 1.0, so with
1.0.x the import fails right away. This also makes Apple Silicon impossible: the macOS
wheels have never contained `tasks.cc`, and Linux ARM wheels only appeared in mediapipe
1.0, which Model Maker cannot use. An x86_64 Linux machine is needed, either locally or in
Colab.

Second, `setuptools` has to be below version 81, because Model Maker uses `pkg_resources`,
which was removed in 81.

Third, Python has to be between 3.9 and 3.11. Colab now runs Python 3.13, where the Model
Maker package cannot be installed at all, so I built a separate 3.11 environment with `uv`.

### 2.2 Data and training configuration

All experiments use the android figurines dataset that comes with the official
customization guide. It has 62 training and 10 validation images, with 75 and 17
annotations, and three categories: `background`, `android` and `pig_android`. The objects in
these photographs are large, easy to tell apart, and the two real classes are roughly
balanced. None of the dataset properties suspected in [1] is present, which is why this
dataset is a useful control.

I kept the MediaPipe default hyperparameters everywhere. These are also the settings
reported in [1]: learning rate 0.3, batch size 8, 30 epochs, cosine decay over 30 epochs,
decay alpha 1.0. For QAT I used the `QATHParams` defaults: learning rate 0.3, 15 epochs,
decay steps 8, decay rate 0.96. Nothing was tuned. The goal was first to reproduce the
reported behavior, and then to change one thing at a time.

Model Maker offers four detector specifications and I tested all of them:
`MOBILENET_MULTI_AVG_I384` (the one used in [1]), `MOBILENET_MULTI_AVG`, `MOBILENET_V2` and
`MOBILENET_V2_I320`.

### 2.3 Evaluation

I report two different measurements, and it is important not to mix them up.

The first one I call the *Keras metric*. It comes from `ObjectDetector.evaluate()` and
measures the model as it exists in memory during training.

The second one I call the *exported metric*. Here I take the converted `.tflite` file, run
it on the validation images through the MediaPipe Tasks `ObjectDetector` API, and score the
detections with `pycocotools`. This is the model that would actually be installed on a
phone.

The two numbers can disagree, and that tells us where the problem is. If the model is
already broken in memory, the problem is in training. If it is fine in memory but broken
after conversion, the problem is in the conversion step. This is how I answer RQ5, and it is
why both numbers appear everywhere below.

The ground truth needed one fix before it could be scored. Model Maker writes a
`labels.json` that looks like COCO but is not valid COCO: the annotations have no `id`,
`area` or `iscrowd` fields, which `pycocotools` needs, and the category list includes a
synthetic `background` class at index 0. I add the missing fields and drop the background
class in code, without editing the data files.

One more detail matters in the learning-rate sweep. Every QAT run starts with
`restore_float_ckpt()`, which brings back the original float weights. Without it, the second
run would train on the already broken output of the first one, the third would break it
further, and the whole table would mean nothing.

---

## 3. Results

### 3.1 RQ1 — the failure mode depends on the dependency version

| tensorflow-model-optimization | What `quantization_aware_training()` does |
|---|---|
| 0.7.3 | Raises `RuntimeError: Layer conv2dbn_block_3: <Conv2DBNBlock> is not supported`. The error comes from `official.projects.qat.vision.factory.build_qat_retinanet`, which calls `tfmot.quantization.keras.quantize_apply`. QAT never starts. |
| 0.7.5 | Finishes normally and reports no error, but the resulting model no longer works. |

I hit the 0.7.3 behavior first, on both MultiHW-AVG specifications, and only got QAT to run
at all after upgrading to 0.7.5.

This matters on its own. The same code, the same model and the same data give either a
crash or a silent loss of 99.8% of the accuracy, and which one you get depends on a package
the user never installs directly. `tensorflow-model-optimization` comes in as a dependency
of `tf-models-official`, so its version is normally chosen by the resolver.

The silent case is the more dangerous one. `quantization_aware_training()` returns without
complaining, `export_model()` writes a `.tflite` file of the expected size, and nothing in
the process says anything is wrong. If a pipeline does not evaluate the model after
quantization, it will ship a detector that does not work.

All results below use 0.7.5.

### 3.2 RQ2 — the collapse reproduces on 62 toy images

Keras metrics for `MOBILENET_MULTI_AVG_I384`, the specification used in [1], with three
random seeds:

| Seed | Float AP | After QAT | Retained |
|---|---|---|---|
| 0 | 0.9030 | 0.0021 | 0.23% |
| 1 | 0.9223 | 0.0006 | 0.07% |
| 2 | 0.9158 | 0.0014 | 0.16% |

The mean float AP is 0.9137 with a standard deviation of 0.0098, and every seed loses more
than 99.7% of it after QAT. So this is not one bad random start.

The same failure has now been seen three times, on two datasets that have nothing in common:

| Source | Data | AP float | AP after QAT | Retained |
|---|---|---|---|---|
| Forum report [2], Dec 2023 | 62 toy images | 0.883 | 0.0056 | 0.6% |
| Malta et al. [1], 2026 | 1770 pantograph images | 0.797 | 0.028 | 3.5% |
| This work, 3 seeds | 62 toy images | 0.9137 ± 0.0098 | 0.0014 | 0.15% |

It helps to compare the two datasets directly. The one used here has 62 training images
instead of 1770, two real object classes that are roughly balanced instead of four that are
not, and large toy figurines instead of small metal parts on a pantograph. Nothing about it
is industrial, and nothing about it is fine-grained.

The collapse is the same on a dataset with none of the suspected properties. So three of
the candidate causes in [1], dataset size, class imbalance and the difficulty of locating
small parts, are not needed for the failure to happen.

### 3.3 RQ3 — every supported specification is affected

Seed 0, Keras metrics:

| Specification | Float AP | After QAT | Retained |
|---|---|---|---|
| MOBILENET_MULTI_AVG_I384 | 0.9030 | 0.0021 | 0.23% |
| MOBILENET_MULTI_AVG | 0.6679 | 0.0025 | 0.37% |
| MOBILENET_V2 | 0.8481 | 0.0536 | 6.3% |
| MOBILENET_V2_I320 | 0.8916 | 0.1653 | 18.5% |

The two MobileNet-V2 backbones lose about ten times less accuracy than the MultiHW-AVG
ones, but none of the four is usable afterwards. Even the best case loses 81% of its average
precision, where a working quantization pipeline should cost one or two points. The
specification used in [1] is the worst of the four.

The difference between the architectures is interesting in itself. `Conv2DBNBlock`, the
layer named in the tfmot 0.7.3 error, is part of the MultiHW-AVG backbone and does not exist
in V2. So the V2 specifications would probably run under 0.7.3 as well, although I did not
test that. This means the problem is not one unsupported layer. The
failure appears on every architecture, and only the severity changes.

### 3.4 RQ4 — the learning rate is not responsible

`QATHParams` uses a default learning rate of 0.3. That is a large step for training a model
that has already converged, so it was the first thing I suspected. It turned out to be
wrong.

`MOBILENET_MULTI_AVG`, one float baseline at AP 0.6636, with one QAT run per learning rate.
Each run starts from the restored float checkpoint.

| QAT learning rate | AP | Retained |
|---|---|---|
| 0.3 (default) | 0.0016 | 0.25% |
| 0.03 | 0.0000 | 0% |
| 0.003 | 0.0000 | 0% |

Making the learning rate a hundred times smaller did not bring the accuracy back. It removed
what little accuracy was left. A smaller step should change the weights less, so this is the
opposite of what the hypothesis predicts, and it suggests the weights are not the problem.

### 3.5 RQ5 — the damage does not come from the training steps

The way to test that properly is to stop the optimizer from changing the weights. With a
learning rate of zero, no gradient step has any effect, so the trained weights stay the same
and the difference has to come from what was added around them.

This was a separate run, with its own float baseline at AP 0.7622:

| QAT learning rate | AP | Retained |
|---|---|---|
| 0.0 | 0.0000 | 0% |
| 1e-10 | 0.0000 | 0% |

**The accuracy is zero even though the optimizer changed nothing.** This points to
`convert_to_qat()`, the step that adds the simulated quantization nodes to the detection
graph.

One gap remains. A run at learning rate zero still executes the training loop, and the
moving averages of batch normalization and the ranges of the simulated quantizers are
updated there without gradients. Evaluating the converted model with no training steps at
all would separate the two. I have not done that run.

The other end of the pipeline confirms this. The exported fp32 model scores AP 0.6674, and
the Keras evaluation of the same run gives 0.6679 — a difference in the fourth decimal
place. (On the I384 specification the gap is larger, 0.9340 in memory against 0.8806
exported, but AP@50 is 1.0000 in both.) The conversion to TFLite is not where the accuracy
is lost.

So the evidence points to the QAT graph transformation, between training and export, and no
learning rate I tried makes a difference.

### 3.6 RQ6 — post-training quantization is not affected

These are the exported models, evaluated through the MediaPipe Tasks API on the validation
split.

`MOBILENET_MULTI_AVG_I384`, the specification used in [1]:

| Variant | AP@[.50:.95] | AP@50 | AP@75 | F1 | Size |
|---|---|---|---|---|---|
| fp32 | 0.8806 | 1.0000 | 1.0000 | 1.0000 | 13.01 MB |
| float16 PTQ | 0.8276 | 0.9406 | 0.9406 | 0.9412 | 6.95 MB |
| **int8 PTQ** | 0.7424 | **1.0000** | 0.8892 | 0.9714 | **4.17 MB** |
| int8 QAT | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 4.11 MB |

`MOBILENET_MULTI_AVG`:

| Variant | AP@[.50:.95] | AP@50 | AP@75 | F1 | Size |
|---|---|---|---|---|---|
| fp32 | 0.6674 | 0.8686 | 0.8686 | 0.8750 | 12.64 MB |
| float16 PTQ | 0.6674 | 0.8686 | 0.8686 | 0.8750 | 6.58 MB |
| int8 PTQ | 0.5139 | 0.7584 | 0.7290 | 0.7857 | 3.80 MB |
| int8 QAT | 0.0003 | 0.0018 | 0.0000 | 0.0114 | 3.74 MB |

On the I384 specification, int8 post-training quantization keeps AP@50 at 1.0000 and makes
the model 3.1 times smaller. Every object is still found at the standard threshold. The only
thing that gets worse is precise localization: AP@75 drops from 1.0000 to 0.8892. The int8
QAT model comes from the same float checkpoint, is 1.4% smaller on disk, and scores zero on
everything.

So converting this architecture to int8 is not the problem. The QAT path is.

One odd result is worth pointing out instead of hiding. On I384, float16 PTQ scores lower
than int8 PTQ at AP@50 (0.9406 against 1.0000), which is backwards: float16 keeps more
precision and should do at least as well. With only 17 annotations in the validation split,
one missed box changes AP@50 by several points, so I read this as noise from the small
sample rather than a real ordering.

### 3.7 Incidental observations

**Object-size metrics.** `APs` and `APm` come out as −1.000 in every run I made. Malta et
al. see the same thing and suggest their evaluation subset may not have had objects in those
size bands [1, Sec. 5]. The same −1.000 appears on an unrelated toy dataset, so this comes
from how the COCO area thresholds interact with the resizing, not from their data.

**Variance depends on the specification.** Three float baselines of `MOBILENET_MULTI_AVG`
with the same configuration and the same seed gave AP 0.6679, 0.6636 and 0.7622, a spread of
about ten points. The same thing on I384 gave a spread of two points. So the instability
comes from the lower-resolution specification, not from the pipeline as a whole. Setting the
seed also does not fully fix the outcome: a fourth I384 run with seed 0, from a different
script, gave 0.9340, three points outside the range of the three seeded runs. I think this
comes from GPU nondeterminism.

**How F1 is computed.** Malta et al. compute F1 = 2PR/(P+R), taking P from AP@[0.50:0.95]
and R from AR@[0.50:0.95] at maxDets=100 [1, Sec. 5]. Both are averages over ten IoU
thresholds rather than precision and recall at one operating point. For comparison, on the
float models measured here the two definitions give 0.8750 against 0.6869 (MULTI_AVG) and
1.0000 against 0.8898 (I384).

---

## 4. What this means in practice

If you are putting a MediaPipe object detector on a phone or a headset:

1. **Avoid `quantization_aware_training()`.** It failed on all four supported detector
   specifications, lowering the learning rate did not help, and with
   `tensorflow-model-optimization` 0.7.5 it fails without saying anything. The call returns
   normally and the exported file looks fine. If you do not evaluate the model after
   quantization, you will ship a detector that does not work.
2. **Use post-training quantization instead.** It is one line of code, nothing in the
   documentation says it is worse for this case, and it kept AP@50 unchanged on the
   specification I tested.
3. **Evaluate the exported model, not the one in memory.** They are different measurements
   and they can disagree.
4. **Pin `tensorflow-model-optimization` yourself.** Its version decides whether the failure
   is loud or silent.

For the pantograph assistant in [1] this suggests that int8 deployment is still open: on the
control dataset, PTQ of the same specification gives a file 3.1 times smaller with no loss at
AP@50.

---

## 5. Limitations

**One dataset.** Everything here runs on the 62-image official example. That is on purpose
for RQ2, since the whole point is that no special dataset properties are needed to cause the
failure. But it also means the numbers do not represent a real deployment. A second dataset
shaped like the one in [1] — around 1770 images, four imbalanced classes, frames taken from
video — would make the general claim stronger.

**Ten validation images.** Metrics computed over 17 annotations are rough. Small
differences, like the float16 and int8 inversion in Section 3.6, mean nothing.

**Seeds cover only part of the work.** I ran three seeds on the specification used in [1].
The comparison across architectures in Section 3.3 and the learning-rate sweep in Section
3.4 are single runs, and the sweep is part of the main argument, so it should be repeated.

**Nothing was measured on a device.** I report model sizes, but not latency, memory use or
energy on real hardware. Quantization is justified by those numbers rather than by file
size, so they are the next thing to measure.

**Some artifacts were lost.** The Colab VM was recycled before I downloaded the exported
models and metric files from the seed and cross-architecture runs. Those numbers were
recorded from the run output and can be reproduced with the released notebook, but the
`.tflite` files themselves are not part of the release.

**The exact cause is still unknown.** The evidence points to the graph transformation and
not to the training steps or the export, but I did not identify the operation responsible,
and the zero-step control described in Section 3.5 is missing. Quantizing the box regression
head is one candidate, since AP@75 drops faster than AP@50 in every configuration I
measured.

---

## 6. Conclusion

The QAT accuracy collapse in MediaPipe Model Maker object detectors comes from the
toolchain, most likely from its graph transformation step. It does not need a small
industrial dataset, class imbalance, fine-grained objects or a high learning rate. It
reproduces on 62 photographs of toy figurines, across three seeds, on all four supported
detector specifications, and it still happens at a learning rate of zero. Whether it shows
up as a crash or as a silently broken model depends on the version of a dependency the user
never installs directly.

Post-training quantization on the same architectures and the same checkpoints works fine,
keeping AP@50 at 1.000 at 3.1 times compression on the specification used in the work that
started this. Int8 deployment with this toolchain is possible, through PTQ.

The code, package versions, metrics and logs are in this repository.

---

## References

[1] A. Malta, M. Mendes, T. Farinha, A. J. Marques Cardoso. Augmented reality maintenance
assistant using MobileNet for object recognition. *Results in Engineering* 30 (2026) 111139.
https://doi.org/10.1016/j.rineng.2026.111139

[2] MediaPipe: massive accuracy loss with quantization-aware training. Google AI Developers
Forum, December 2023.
https://discuss.ai.google.dev/t/mediapipe-massive-accuracy-loss-with-quantization-aware-training/23177

[3] MediaPipe Model Maker. Google AI Edge documentation.
https://developers.google.com/edge/mediapipe/solutions/model_maker
