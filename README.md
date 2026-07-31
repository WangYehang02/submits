# FMGAD

Unsupervised graph anomaly detection with residual-augmented latent flow matching and local-prior polarity calibration.

## Requirements

Python 3.8+. Install PyTorch and PyG for your CUDA version, then:

```bash
pip install -r requirements.txt
```

## Run

```bash
python main_train.py --config configs/books.yaml --seed 42 --device 0
```

Save metrics as JSON:

```bash
python main_train.py --config configs/books.yaml --seed 42 --device 0 --result-file results/books_seed42.json
```

Available configs: `books`, `disney`, `enron`, `reddit`, `weibo`.

Environment variables:

- `FMGAD_MODEL_ROOT`: checkpoint directory (default `./models`)
- `FMGAD_RUN_TAG_SUFFIX`: optional suffix to isolate concurrent runs
- `FMGAD_INFERENCE_SEED`: inference noise seed (default `1729`)

## Structure

```text
main_train.py
configs/
fmgad/
  cli.py
  detector.py
  graph_ops.py
  losses.py
  residuals.py
  scoring.py
  models/
    autoencoder.py
    flow_matching.py
```
