# MinimaxLOO

Estimate the probability that a frozen classifier is correct. Install with `pip install -r requirements.txt`.

```python
from minimax_loo import MinimaxLOO

model = MinimaxLOO().fit(calibration_logits, labels)
confidence, rank = model.predict(test_logits)
```

Use one row per example, one column per class and zero-based labels. To include features, pass `h=features, W=head_weights` to fit and matching test features to predict. Set `transductive=True` for unlabeled batches of at least 32 examples. Higher rank scores indicate more reliable predictions.

## Benchmarks

Run from the repository root on a compute server. Extraction uses CUDA and downloads the public models and datasets.

```sh
pip install -r benchmarks/requirements.txt
export PYTHONHASHSEED=0
python -m benchmarks.extract
python -m benchmarks.evaluate
python -m benchmarks.stopping
python -m benchmarks.corruptions
```

The evaluator writes paired scores, task bootstrap intervals and ablations to `results`. The stopping benchmark uses the digits dataset on CPU.

For existing score archives, run `python -m benchmarks.archive splits.csv`. Supply columns `source,target,track,pair,model,budget,rep`. Each source or target is a NumPy NPZ file with `logits` and `y_true`. Leave target empty for within-task splits. Use `vision` as the track for the visual comparison.
