import json
import pathlib
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, recall_score, precision_score, confusion_matrix
from model import make_data, make_pipeline

def choose_threshold(y, p, cost_fn=5, cost_fp=1):
    thresholds = np.linspace(.05, .80, 151)
    best = None
    for t in thresholds:
        pred = (p >= t).astype(int)
        fn = ((y == 1) & (pred == 0)).sum()
        fp = ((y == 0) & (pred == 1)).sum()
        cost = cost_fn * fn + cost_fp * fp
        if best is None or cost < best[0]:
            best = (cost, float(t))
    return best[1]

def main():
    out = pathlib.Path("artifacts")
    out.mkdir(exist_ok=True)
    df = make_data()
    X, y = df.drop(columns="default"), df.default
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, stratify=y, random_state=42)
    pipe = make_pipeline()
    pipe.fit(Xtr, ytr)
    p = pipe.predict_proba(Xte)[:, 1]
    threshold = choose_threshold(yte.to_numpy(), p)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
    metrics = {
        "roc_auc": roc_auc_score(yte, p),
        "pr_auc": average_precision_score(yte, p),
        "brier": brier_score_loss(yte, p),
        "threshold": threshold,
        "recall": recall_score(yte, pred),
        "precision": precision_score(yte, pred),
        "false_positive_rate": fp / (fp + tn)
    }
    joblib.dump(pipe, out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
