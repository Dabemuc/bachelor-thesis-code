"""Test PyTorch-FP32-Referenz vs. ONNX (onnxruntime, CPU): gleiche Logits?

Vergleicht die gespeicherten PyTorch-Logits eines FP32-Referenzlaufs mit den Logits des ONNX-Modells
(onnxruntime) auf denselben Bildern und mit demselben Preprocessing (thesis.common.preprocess).

    python3 scripts/check_onnx_vs_pytorch.py <repo> <fp32-run-ordner> <onnx-datei> <out.json> [n]

Lauf 18.12.2026 (Claude, Linux-VM auf dem Mac, onnxruntime 1.23.2): Ergebnisse in results/20261218_onnx_vs_pytorch/."""
import sys, json, time, hashlib
from pathlib import Path
import numpy as np, onnxruntime as ort
repo = Path(sys.argv[1]); run = repo / "results" / sys.argv[2]; onnx_path = repo / "artifacts" / "onnx" / sys.argv[3]
out = Path(sys.argv[4])
sys.path.insert(0, str(repo / "src"))
from thesis.common.preprocess import load_uint8, normalize, to_nchw_batch
meta = json.load(open(run / "meta.json"))
subset = repo / "data" / "subsets" / meta["config"]["subset"]
items = [l.split("\t")[0] for l in open(subset) if l.strip() and not l.startswith("#")]
z = np.load(run / "logits.npz"); N = int(sys.argv[5]) if len(sys.argv) > 5 else None; ids = list(z["ids"])[:N]; ref = z["logits"][:N]
sha = hashlib.sha256(open(onnx_path, "rb").read()).hexdigest()
so = ort.SessionOptions(); so.intra_op_num_threads = 4
sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0].name
byname = {Path(p).name.rsplit(".",1)[0]: p for p in items}
res = np.zeros_like(ref); t0 = time.time()
for n, i in enumerate(ids):
    p = byname.get(i) or byname.get(Path(i).name.rsplit(".",1)[0])
    x = to_nchw_batch(normalize(load_uint8(repo / "data" / "images" / p))).astype(np.float32)
    res[n] = sess.run(None, {inp: x})[0][0]
d = np.abs(res - ref)
t1r, t1o = ref.argmax(1), res.argmax(1)
t5 = lambda a: np.argsort(-a, 1)[:, :5]
top5_same = np.mean([set(a) == set(b) for a, b in zip(t5(ref), t5(res))])
rel = d.max(1) / np.abs(ref).max(1)
summary = dict(run=sys.argv[2], onnx=sys.argv[3], onnx_sha256=sha, ort=ort.__version__, n=len(ids),
    max_abs=float(d.max()), mean_abs=float(d.mean()), p99_per_image_max=float(np.quantile(d.max(1), .99)),
    max_rel_to_logit_range=float(rel.max()), top1_agree=float((t1r == t1o).mean()), top1_disagree_n=int((t1r != t1o).sum()),
    top5_set_agree=float(top5_same), ref_logit_absmax=float(np.abs(ref).max()), seconds=round(time.time()-t0,1))
json.dump(summary, open(out, "w"), indent=1); print(json.dumps(summary, indent=1))
