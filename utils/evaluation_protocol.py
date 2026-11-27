"""Paper inference and the unchanged historical FIAD metric contract."""
METRIC_PROTOCOL = "fiad_pa_binary_vus_100_v1"
EVALUATION_PROTOCOL = "paper_timestamp_fiad_pa_v2"
SIX_METRICS = ("pa_accuracy", "pa_precision", "pa_recall", "pa_f_score", "VUS_ROC", "VUS_PR")
FULL_MODEL = dict(feature_mode='full', conv_type='wavelet', reconstruction_mode='bidirectional',
                  evidence_mode='both', aggregation_mode='topk')

def is_full_model(record):
    return all(str(record.get(key, value)) == value for key, value in FULL_MODEL.items())

def verify_metric_contract():
    """Reject accidental changes to the six-metric/PA implementation."""
    from pathlib import Path
    import hashlib
    import json
    root = Path(__file__).resolve().parent.parent
    contract = json.loads((root / 'metrics' / 'metric_contract.json').read_text(encoding='utf-8'))
    for name, expected in contract['sha256'].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'Frozen FIAD metrics/PA implementation changed: {name}')
