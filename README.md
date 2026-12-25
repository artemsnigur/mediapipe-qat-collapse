# QAT collapse in MediaPipe Model Maker object detectors

A reproducibility study. Quantization-aware training (QAT) in MediaPipe Model Maker takes an
object detector from an AP of about 0.9 to about 0.002. This repository shows that the
collapse does not need a difficult dataset, finds where in the pipeline it appears, and
checks a quantization path that works.

This work is part of my research at [RCM2+](https://rcm2pt.org), a research centre in Coimbra, Portugal.

![AP before and after QAT for four detectors, and AP of the exported files](docs/figures/overview.png)

Full write-up: [docs/write-up.md](docs/write-up.md)

## Background

Malta, Mendes, Farinha and Marques Cardoso ([*Results in Engineering* 30 (2026) 111139](https://doi.org/10.1016/j.rineng.2026.111139))
trained a detector for railway pantograph parts. AP was 0.797 before QAT and 0.028 after it.
They left the cause open and named the dataset (small, unbalanced, with small parts) and the
training settings as candidates.

A [report on the Google AI Developers Forum](https://discuss.ai.google.dev/t/mediapipe-massive-accuracy-loss-with-quantization-aware-training/23177)
from December 2023 describes the same collapse after running the official tutorial unchanged,
on 62 photographs of toy figurines. I used that tutorial dataset as a control: its objects are
large and its classes are balanced.

## Results

| Question | Answer |
|---|---|
| Does the collapse reproduce on the toy dataset? | Yes. On three seeds, 0.07% to 0.23% of AP is left |
| Does it depend on the detector? | All four Model Maker specifications are affected; 0.23% to 18.5% of AP is left |
| Is the learning rate the cause? | No. Lower rates do not help, and AP is zero even at a learning rate of 0 |
| Is TFLite export the cause? | No. The exported FP32 file keeps its accuracy |
| Does the package version matter? | Yes. With `tensorflow-model-optimization` 0.7.3 QAT stops with an error, with 0.7.5 it finishes and returns a broken model |
| Does post-training quantization work? | Yes. INT8 PTQ keeps AP50 at 1.000 in a file 3.1 times smaller |

The evidence points to the step that converts the model to a QAT graph. **In practice: use
post-training quantization with this toolchain, and always score the exported file**, because
the broken model is produced without any warning.

### Limits

- The validation set has 10 images and 17 objects, so small differences mean nothing.
- The learning-rate sweep and the comparison of specifications are single runs.
- The faulty operation is not identified. At a learning rate of 0, batch-normalization
  statistics and quantizer ranges are still updated, so a run with no training steps at all is
  needed to pin the failure to the conversion alone.
- The result files of the seed and specification runs were lost with the Colab VM. Their
  printed output is kept in [`seeds_and_specs.log`](results/colab/seeds_and_specs.log).

## Reproduce

**Check the numbers (a few seconds, any computer).** The detections of every exported model
are saved here, so the metrics can be recomputed without running a model:

```sh
pip install -r requirements.txt
curl -LO https://storage.googleapis.com/mediapipe-tasks/object_detector/android_figurine.zip
mkdir -p data && unzip -q android_figurine.zip -d data

python src/eval_tflite.py --rescore \
    --run-dir results/colab/MOBILENET_MULTI_AVG_I384 \
    --val-dir data/android_figurine/validation

python src/plots.py   # redraws the figure
pytest                # tests of the metric code
```

**Train again (Colab with a GPU).** Open
[`notebooks/qat_collapse_colab.ipynb`](notebooks/qat_collapse_colab.ipynb). Model Maker needs
x86-64 Linux: the package it imports from MediaPipe 0.10 is missing in the macOS wheels.

Model Maker is no longer maintained, so the exact versions are part of the result:

| Package | Version | Why |
|---|---|---|
| Python | 3.11 | no Model Maker wheel for 3.12 and later |
| mediapipe-model-maker | 0.2.1.4 | last release |
| mediapipe | 0.10.14 | the import fails with 1.0 |
| tensorflow, tf-keras | 2.15.1 | |
| tf-models-official | 2.15.0 | contains the QAT code |
| tensorflow-model-optimization | 0.7.5 | 0.7.3 raises an error on `Conv2DBNBlock` |
| numpy | 1.26.4 | must be below 2 |
| setuptools | below 81 | Model Maker uses `pkg_resources` |

## Contents

```
docs/write-up.md      method, results and limits in full
notebooks/            the Colab notebook: environment, training, export
src/colab/            the scripts the notebook runs
src/eval_tflite.py    scores the exported .tflite files, or the saved detections
src/metrics.py        COCO metrics, precision-recall curve, F1 at the best threshold
src/plots.py          the figure above
results/colab/        metrics, detections, logs and the environment report of each run
tests/                tests of the metric code
```

## License

Code and text: [MIT](LICENSE). The figurines dataset belongs to Google and is downloaded, not
included.
