"""Metrics (only if annotations exist)."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from snorkel.labeling.model import MajorityLabelVoter

from . import config as cfg
from .config import TRUE, FAKE, ABSTAIN
from .prompts import PROMPTS


def report(name, preds, y):
    preds = np.asarray(preds)
    mask = preds != ABSTAIN
    if mask.sum() == 0:
        return dict(name=name, coverage=0.0, accuracy=np.nan, f1_fake=np.nan, n=0)
    return dict(
        name=name,
        coverage=round(float(mask.mean()), 3),
        accuracy=round(accuracy_score(y[mask], preds[mask]), 3),
        f1_fake=round(f1_score(y[mask], preds[mask], pos_label=FAKE,
                               zero_division=0), 3),
        n=int(mask.sum()),
    )


def evaluate_all(L, lf_names, y, final_preds):
    rows = [report("Snorkel_ensemble", final_preds, y)]

    mv = MajorityLabelVoter(cardinality=2)
    rows.append(report("Majority_vote_all",
                       mv.predict(L, tie_break_policy="abstain"), y))

    groups = {
        "PLM_only": [i for i, n in enumerate(lf_names)
                     if n in [f"lf_{p.lower()}" for p in cfg.PLM_MODELS]],
        "LLM_only": [i for i, n in enumerate(lf_names)
                     if n[3:] in PROMPTS or n == "lf_title_clickbait"],
        "Rules_only": [i for i, n in enumerate(lf_names)
                       if n in ("lf_source_credibility", "lf_suspicious_source",
                                "lf_missing_attribution", "lf_factcheck_phrasing")],
    }
    for gname, idx in groups.items():
        if idx:
            rows.append(report(f"MV_{gname}",
                               mv.predict(L[:, idx], tie_break_policy="abstain"), y))

    for j, n in enumerate(lf_names):
        rows.append(report(n, L[:, j], y))

    res = pd.DataFrame(rows)
    print("\n" + "=" * 70)
    print("RÉSULTATS (sur les lignes où le système vote)")
    print("=" * 70)
    print(res.to_string(index=False))

    mask = np.asarray(final_preds) != ABSTAIN
    if mask.sum() > 0:
        print("\nMatrice de confusion Snorkel (lignes = vrai, colonnes = prédit ; 0=TRUE, 1=FAKE) :")
        print(confusion_matrix(y[mask], np.asarray(final_preds)[mask], labels=[TRUE, FAKE]))
    return res
