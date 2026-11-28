# Generated metric weights

Run `python environment/fetch_metric_weights.py` to populate
`assets/metric_weights/` and the standard Torch checkpoint cache. The script
uses immutable URLs and rejects files whose SHA-256 digest differs from the
release lock.
