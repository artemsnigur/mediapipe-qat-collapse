import inspect, json, sys, platform

report = {"python": sys.version.split()[0], "platform": platform.platform(),
          "imports": {}, "api": {}, "problems": []}

for name in ["numpy", "tensorflow", "mediapipe", "mediapipe_model_maker"]:
    try:
        m = __import__(name)
        v = getattr(m, "__version__", "?")
        report["imports"][name] = v
        print(f"  ok    {name:<24} {v}")
    except Exception as e:
        report["imports"][name] = f"FAILED: {e}"
        report["problems"].append(f"{name}: {e}")
        print(f"  FAIL  {name:<24} {type(e).__name__}: {e}")

try:
    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    report["gpu"] = [g.name for g in gpus]
    print(f"\n  GPU visible to TF: {report['gpu'] or 'NONE (will run on CPU)'}")
except Exception as e:
    print(f"\n  GPU check failed: {e}")

if "FAILED" not in str(report["imports"].get("mediapipe_model_maker", "")):
    from mediapipe_model_maker import object_detector, quantization
    checks = [
        (object_detector.Dataset, "from_coco_folder", "COCO folder loader"),
        (object_detector, "HParams", "baseline hyperparameters"),
        (object_detector, "QATHParams", "QAT hyperparameters"),
        (object_detector.ObjectDetector, "create", "training entry point"),
        (object_detector.ObjectDetector, "evaluate", "Keras-side COCO metrics"),
        (object_detector.ObjectDetector, "quantization_aware_training", "the QAT path"),
        (object_detector.ObjectDetector, "restore_float_ckpt", "CRITICAL: rewind between QAT runs"),
        (object_detector.ObjectDetector, "export_model", "writes the .tflite"),
        (quantization.QuantizationConfig, "for_float16", "PTQ float16"),
        (quantization.QuantizationConfig, "for_int8", "PTQ int8"),
    ]
    print("\n--- api surface ---")
    for owner, attr, why in checks:
        try:
            obj = getattr(owner, attr)
            try:
                sig = str(inspect.signature(obj))
            except (TypeError, ValueError):
                sig = "(n/a)"
            report["api"][attr] = sig
            print(f"  ok    {attr:<32}{sig}")
        except AttributeError:
            report["api"][attr] = "MISSING"
            report["problems"].append(f"missing: {attr} ({why})")
            print(f"  MISS  {attr:<32}<-- {why}")

    specs = [s for s in dir(object_detector.SupportedModels) if not s.startswith("_")]
    report["supported_models"] = specs
    print("\n--- model specs ---")
    for s in specs:
        mark = "   <-- used in the pantograph study" if s == "MOBILENET_MULTI_AVG_I384" else ""
        print(f"  {s}{mark}")

print("\n" + ("PROBLEMS:\n  " + "\n  ".join(report["problems"])
              if report["problems"] else "Stack usable."))
json.dump(report, open("/content/env_report.json", "w"), indent=2)
