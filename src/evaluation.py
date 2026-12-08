"""Binary metrics for the held-out human labels."""
from math import sqrt

from sklearn.metrics import confusion_matrix


def evaluate(y_true, y_pred):
    tn, fp, fn, tp = map(int, confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())
    return metrics_from_counts(tp=tp, fp=fp, fn=fn, tn=tn)


def metrics_from_counts(tp, fp, fn, tn):
    """Calculate scores from saved confusion counts, including older runs."""
    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    mcc_denominator = sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return dict(
        precision=precision, recall=recall, f1=f1,
        accuracy=(tp + tn) / total if total else 0.0,
        specificity=specificity, false_positive_rate=1 - specificity if tn + fp else 0.0,
        balanced_accuracy=(recall + specificity) / 2,
        mcc=(tp * tn - fp * fn) / mcc_denominator if mcc_denominator else 0.0,
        tp=tp, fp=fp, fn=fn, tn=tn,
    )
