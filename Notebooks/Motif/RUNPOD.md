# Running the Layer 1 cross-model notebooks on RunPod

These notebooks (`22s`, `22a`–`22d`, `23`) need no Google Drive. Every input is downloaded over HTTP, and the only
outputs `23` needs are a few small CSVs.

## 1. The pod

Any CUDA image with PyTorch; a 24 GB card (L4, A10, 4090) is enough for `22b`, `22c`, `22d`. `22a` is NT 2.5B —
give it 40–80 GB (A100, H100) or lower `REGISTRY["nt2p5b"]["batch"]`.

Volume: 50 GB on `/workspace` is comfortable. The probe files are ~300 MB; one model's projections are ~0.5–1 GB.

## 2. Nothing to configure

The notebooks work out which machine they are on. On Colab they mount Drive as before; anywhere else they use
`/workspace/motif_token_study` and never import `google.colab`. The first cell prints the path it chose. To put the
data somewhere else, set `WORK_DIR` in the environment or edit that one line.

Use a **network volume** so `/workspace` survives the pod: a volume keeps its data whether the pod is stopped or
terminated, while a pod's own disk only survives a stop. A network volume is tied to one data center, and choosing
one filters the GPU list to that data center. It keeps billing storage after you stop using it, so delete it from the
Storage page when the runs are done.

## 3. Build the inputs, once per pod

Run `22s - Layer 1 PBM Cross-Model - Inputs From Scratch (no Drive).ipynb`. CPU only, about half an hour,
~400 MB downloaded. It writes `pbm/probes/`, `pbm/experiments.csv`, `pbm/jaspar_core.json` and `pbm/pwm_results.csv`
— the same files `16`'s Sections 0–1 wrote to Drive, and deterministic, so the numbers match.

Skip it only if `$WORK_DIR/pbm/experiments.csv` is already there.

## 4. The models

One notebook per model, independent; run them in parallel on separate pods, or one after another on one pod.

| notebook | model | readout | note |
|---|---|---|---|
| `22c` | GENA-LM large | tokmax | the cheapest, start here |
| `22d` | HyenaDNA 1M | mean | causal, so no max-over-tokens readout; compares against `cav/nt500m/` |
| `22b` | DNABERT-2 117M | tokmax | one sequence at a time, so `PROBE_CAP = 20000` per design |
| `22a` | NT 2.5B | tokmax | slowest and largest; run it last |

Section 2 needs the GPU. Section 3 is CPU and can run on the same pod straight after.

Section 2 is resumable: a design whose `.npz` files all exist is skipped, so a pod that dies partway can be
restarted on the same volume.

## 5. Getting the results off the pod

`23` only needs, per model:

```
pbm/cav_by_layer_<variant>.csv
pbm/cav_results_<variant>.csv
```

A few hundred KB each. Download them from the Jupyter file browser, or

```bash
cd "$WORK_DIR/pbm" && tar czf /workspace/layer1_results.tgz cav_by_layer_*.csv cav_results_*.csv cav/*/synthetic_auc.csv
```

and drop them next to `16`'s own results, then run `23` anywhere (Colab, laptop) with `WORK_DIR` pointing at them.
The large `cav/<model>/<design>/*.npz` projections do not need to leave the pod unless the per-layer AUROCs are
to be recomputed.

## 6. If the pod has no `nvidia-smi` in the notebook

`DEV = torch.device("cuda")` is set in the settings cell and never falls back. A pod without a GPU will fail there,
which is the intended behaviour for Section 2.
