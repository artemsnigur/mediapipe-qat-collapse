import json, sys, time, pathlib, traceback
import tensorflow as tf
from mediapipe_model_maker import object_detector, quantization

SPEC = sys.argv[1] if len(sys.argv) > 1 else "MOBILENET_MULTI_AVG_I384"
DATA = pathlib.Path("/content/data/android_figurine")
OUT = pathlib.Path(f"/content/out/{SPEC}")
OUT.mkdir(parents=True, exist_ok=True)
tf.keras.utils.set_random_seed(0)

train_data = object_detector.Dataset.from_coco_folder(str(DATA/"train"), cache_dir="/tmp/c_tr")
val_data = object_detector.Dataset.from_coco_folder(str(DATA/"validation"), cache_dir="/tmp/c_va")
print(f"spec={SPEC}  train={train_data.size}  val={val_data.size}", flush=True)

hparams = object_detector.HParams(
    learning_rate=0.3, batch_size=8, epochs=30,
    cosine_decay_epochs=30, cosine_decay_alpha=1.0,
    export_dir=str(OUT/"exported"))
options = object_detector.ObjectDetectorOptions(
    supported_model=getattr(object_detector.SupportedModels, SPEC), hparams=hparams)

t0 = time.time()
model = object_detector.ObjectDetector.create(
    train_data=train_data, validation_data=val_data, options=options)
train_seconds = time.time() - t0

_, float_metrics = model.evaluate(val_data)
print("\nFLOAT:", float_metrics, flush=True)
model.export_model("model_fp32.tflite")

result = {"spec": SPEC, "train_seconds": train_seconds,
          "float": {k: float(v) for k, v in float_metrics.items()},
          "ptq": {}, "qat": None, "qat_error": None}

# RQ6: post-training quantization from the same float checkpoint
for name, cfg in [("float16", lambda: quantization.QuantizationConfig.for_float16()),
                  ("int8", lambda: quantization.QuantizationConfig.for_int8(
                      representative_data=train_data))]:
    try:
        model.export_model(model_name=f"model_{name}_ptq.tflite",
                           quantization_config=cfg())
        result["ptq"][name] = "exported"
        print(f"PTQ {name}: exported", flush=True)
    except Exception as e:
        result["ptq"][name] = f"FAILED: {e}"
        print(f"PTQ {name} FAILED: {e}", flush=True)

# QAT, allowed to fail without losing the float run
try:
    qat_hparams = object_detector.QATHParams(
        learning_rate=0.3, batch_size=8, epochs=15, decay_steps=8, decay_rate=0.96)
    model.quantization_aware_training(train_data, val_data, qat_hparams=qat_hparams)
    _, qat_metrics = model.evaluate(val_data)
    result["qat"] = {k: float(v) for k, v in qat_metrics.items()}
    print("\nQAT:", qat_metrics, flush=True)
    model.export_model("model_int8_qat.tflite")
    r = result["qat"]["AP"] / result["float"]["AP"]
    result["ap_retention"] = r
    print(f"\nAP retention: {r:.4f}  ->  "
          f"{'COLLAPSE REPRODUCED' if r < 0.2 else 'no collapse'}")
except Exception as e:
    result["qat_error"] = f"{type(e).__name__}: {e}"
    result["qat_traceback"] = traceback.format_exc()
    print(f"\nQAT CRASHED: {type(e).__name__}: {e}")
    print("QAT is unavailable for this spec/version combination.")

json.dump(result, open(OUT/"summary.json", "w"), indent=2)
print(f"\nwrote {OUT}/summary.json")
