"""Calibration (isotonic vs Platt) and operating-point thresholds."""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_curve


class Isotonic:
    name = "isotonic"

    def __init__(self):
        self.model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)

    def fit(self, p, y):
        self.model.fit(p, y)
        return self

    def predict(self, p):
        return self.model.predict(p)


class Platt:
    """Logistic regression on the logit of the raw score."""
    name = "platt"

    def __init__(self):
        self.model = LogisticRegression(C=1e6)  # effectively unregularised

    @staticmethod
    def _x(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, p, y):
        self.model.fit(self._x(p), y)
        return self

    def predict(self, p):
        return self.model.predict_proba(self._x(p))[:, 1]


def choose_and_fit(p, y, time_order):
    """Pick isotonic or Platt, then refit the winner on all of validation.

    Fair comparison: fit each on the EARLIER half of validation, score Brier on
    the LATER half (never judge a calibrator on the data it was fit on).
    """
    idx = np.asarray(time_order)
    half = len(idx) // 2
    fit_idx, eval_idx = idx[:half], idx[half:]
    report = {}
    for cls in (Isotonic, Platt):
        cal = cls().fit(p[fit_idx], y[fit_idx])
        report[cls.name] = round(float(brier_score_loss(y[eval_idx], cal.predict(p[eval_idx]))), 5)
    report["raw"] = round(float(brier_score_loss(y[eval_idx], p[eval_idx])), 5)
    winner = Isotonic if report["isotonic"] <= report["platt"] else Platt
    return winner().fit(p, y), {"brier_on_later_half_of_val": report, "chosen": winner.name}


def operating_point(y, s, target_fpr):
    """Lowest threshold whose FPR stays <= target. Rule: flag if score >= threshold."""
    fpr, tpr, thr = roc_curve(y, s, drop_intermediate=False)
    i = np.where(fpr <= target_fpr)[0][-1]  # fpr is non-decreasing -> best recall under the cap
    return {"target_fpr": target_fpr, "threshold": float(thr[i]),
            "fpr": round(float(fpr[i]), 4), "recall": round(float(tpr[i]), 4)}
