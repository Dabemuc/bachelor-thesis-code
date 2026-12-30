#!/usr/bin/env python3
"""Im DFC-3.33.1-Container aus /work ausführen: python3 scripts/check_hailo_scales.py
Optional einzelne *_quantized.har als Argumente. Liest nur die Modelle.
Ein JSON je Archiv im aktuellen Ordner. Achsen sind nullbasiert.
"""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np


def describe(value):
    if value is None:
        return None
    a = np.asarray(value)
    if not a.size or not np.issubdtype(a.dtype, np.number) or not np.isfinite(a).all():
        raise ValueError("Keine endlichen numerischen Parameter")
    return dict(shape=list(a.shape), minimum=float(a.min()), maximum=float(a.max()),
                varying_axes=[i for i, size in enumerate(a.shape)
                              if size > 1 and np.any(a != np.take(a, [0], axis=i))])


def inspect_model(model):
    rows = {}
    for name in model.layers:
        layer = model.layers[name]
        row = dict(kind=type(layer).__name__)
        rows[name] = row
        for key in ("output_scales", "output_zero_points"):
            values = getattr(layer, key, None)
            row[key] = None if values is None else [describe(x) for x in values]
        op = getattr(layer, "conv_op", None)
        if op is not None:
            row["op"] = type(op).__name__
            row["depthwise"] = bool(getattr(op, "is_depthwise", False))
            for key in ("kernel_scale", "zp_kernel"):
                row[key] = describe(getattr(op, key, None))
    return rows


def main():
    from hailo_sdk_client import ClientRunner, InferenceContext
    from tensorflow.keras import backend
    paths = list(map(Path, sys.argv[1:])) or sorted(Path("artifacts").glob("*_int8_lvl2_k??/*_quantized.har"))
    if not paths:
        sys.exit("Keine Kern-HARs gefunden. Aus /work starten oder HAR-Pfade angeben.")
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1048576), b""):
                digest.update(chunk)
        runner = ClientRunner(har=str(path))
        with runner.infer_context(InferenceContext.SDK_QUANTIZED) as ctx:
            km = runner.get_keras_model(ctx, trainable=True)
            model = km.model
            if not model.built:
                model.build((1, 224, 224, 3))
            rows = inspect_model(model)
            if not any(r.get("kernel_scale") for r in rows.values()):
                sys.exit(f"{path}: keine Gewichtsskalen zugänglich")
            out = Path(f"scales_{path.parent.name}_{digest.hexdigest()[:12]}.json")
            report = dict(har=str(path), sha256=digest.hexdigest(), layers=rows)
            with out.open("x", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            print(out)
        del model, km, runner
        backend.clear_session()


if __name__ == "__main__":
    main()
