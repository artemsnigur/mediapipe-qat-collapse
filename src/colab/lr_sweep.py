import json, sys, time, pathlib, traceback
import tensorflow as tf
from mediapipe_model_maker import object_detector

SPEC = sys.argv[1] if len(sys.argv) > 1 else "MOBILENET_MULTI_AVG"
LRS = [0.0, 1e-10]  # second sweep; the first one used [0.3, 0.03, 0.003]
DATA = pathlib.Path("/content/data/android_figurine")
OUT = pathlib.Path(f"/content/out/{SPEC}_lrsweep")
OUT.mkdir(parents=True, exist_ok=True)
tf.keras.utils.set_random_seed(0)

train_data = object_detector.Dataset.from_coco_folder(str(DATA/"train"), cache_dir="/tmp/c_tr")
val_data = object_detector.Dataset.from_coco_folder(str(DATA/"validation"), cache_dir="/tmp/c_va")

hparams = object_detector.HParams(
    learning_rate=0.3, batch_size=8, epochs=30,
    cosine_decay_epochs=30, cosine_decay_alpha=1.0,
    export_dir=str(OUT/"exported"))
options = object_detector.ObjectDetectorOptions(
    supported_model=getattr(object_detector.SupportedModels, SPEC), hparams=hparams)

print(f"training float baseline once, spec={SPEC}", flush=True)
model = object_detector.ObjectDetector.create(
    train_data=train_data, validation_data=val_data, options=options)
_, float_metrics = model.evaluate(val_data)
ap_float = float(float_metrics["AP"])
print(f"FLOAT AP={ap_float:.4f}", flush=True)

results = {"spec": SPEC, "float": {k: float(v) for k, v in float_metrics.items()}, "sweep": {}}

for lr in LRS:
    print(f"\n=== QAT lr={lr} ===", flush=True)
    try:
        model.restore_float_ckpt()          # rewind to float weights, critical
        t0 = time.time()
        model.quantization_aware_training(
            train_data, val_data,
            qat_hparams=object_detector.QATHParams(
                learning_rate=lr, batch_size=8, epochs=15,
                decay_steps=8, decay_rate=0.96))
        _, m = model.evaluate(val_data)
        ap = float(m["AP"])
        results["sweep"][str(lr)] = {
            "metrics": {k: float(v) for k, v in m.items()},
            "ap_retention": ap / ap_float,
            "seconds": time.time() - t0}
        print(f"lr={lr}  AP={ap:.4f}  retention={ap/ap_float:.4f}", flush=True)
        model.export_model(f"model_int8_qat_lr{lr}.tflite")
    except Exception as e:
        results["sweep"][str(lr)] = {"error": f"{type(e).__name__}: {e}",
                                     "traceback": traceback.format_exc()}
        print(f"lr={lr} FAILED: {e}", flush=True)

model.restore_float_ckpt()
json.dump(results, open(OUT/"lr_sweep.json", "w"), indent=2)

print(f"\n{'lr':>10}{'AP':>10}{'retention':>12}")
print("-" * 32)
print(f"{'float':>10}{ap_float:>10.4f}{1.0:>12.4f}")
for lr in LRS:
    r = results["sweep"][str(lr)]
    if "error" in r:
        print(f"{lr:>10}{'ERROR':>10}")
    else:
        print(f"{lr:>10}{r['metrics']['AP']:>10.4f}{r['ap_retention']:>12.4f}")
print(f"\nwrote {OUT}/lr_sweep.json")
