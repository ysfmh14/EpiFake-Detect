"""Main pipeline: data -> LLM -> PLM -> LFs -> LabelModel -> Excel."""
import os

import numpy as np
import pandas as pd
from snorkel.labeling import PandasLFApplier, LFAnalysis
from snorkel.labeling.model import LabelModel

from . import config as cfg
from .config import TRUE, FAKE, ABSTAIN
from .auth import get_hf_token
from .cache import text_id
from .llm import run_llm_stage
from .nli import run_nli_stage
from .plm import load_plms
from .labeling_functions import build_lfs
from .evaluation import evaluate_all


def main():
    hf_token = get_hf_token()

    # ---------- Data ----------
    df = pd.read_excel(cfg.INPUT_FILE)
    print("Colonnes :", list(df.columns))

    if cfg.TEXT_COLUMN not in df.columns:
        raise ValueError(f"Colonne texte '{cfg.TEXT_COLUMN}' absente : {list(df.columns)}")
    has_source = cfg.SOURCE_COLUMN in df.columns
    has_title_col = cfg.TITLE_COLUMN in df.columns
    has_labels = cfg.LABEL_COLUMN is not None and cfg.LABEL_COLUMN in df.columns
    if not has_source:
        print(f"Pas de colonne '{cfg.SOURCE_COLUMN}' : LFs de source désactivées.")
    if cfg.ENABLE_CLICKBAIT and not has_title_col:
        print(f"Pas de colonne '{cfg.TITLE_COLUMN}' : LF clickbait désactivée.")
    if not has_labels:
        print("Données non annotées : le script produit les labels Snorkel finaux.")

    if cfg.SAMPLE_SIZE is not None:
        df = df.sample(n=min(cfg.SAMPLE_SIZE, len(df)), random_state=cfg.RANDOM_STATE)
    df = df.reset_index(drop=True)
    print("Nombre d'articles :", len(df))

    titles = df[cfg.TITLE_COLUMN].tolist() if has_title_col else [None] * len(df)
    items = [(t, ti) for t, ti in zip(df[cfg.TEXT_COLUMN].tolist(), titles)
             if text_id(t) is not None]

    # ---------- LLM / NLI / PLM ----------
    run_llm_stage(items, hf_token)
    if cfg.ENABLE_NLI:
        run_nli_stage([t for t, _ in items])
    load_plms(hf_token)

    # ---------- Labeling functions ----------
    lfs = build_lfs(has_source, has_title_col)
    lf_names = [lf.name for lf in lfs]
    print(f"\n{len(lfs)} labeling functions :", lf_names)

    L = PandasLFApplier(lfs=lfs).apply(df=df)
    assert L.shape[1] == len(lfs)
    print("Shape de la matrice L :", L.shape)

    y = df[cfg.LABEL_COLUMN].astype(int).values if has_labels else None
    summary = (LFAnalysis(L, lfs).lf_summary(Y=y) if has_labels
               else LFAnalysis(L, lfs).lf_summary())
    print("\n" + summary.to_string())

    # ---------- Label model (ensemble of seeds) ----------
    all_probs = []
    for seed in cfg.SEEDS:
        lm = LabelModel(cardinality=2, verbose=False)
        fit_kwargs = dict(L_train=L, n_epochs=1000, lr=0.01, log_freq=200, seed=seed)
        if cfg.CLASS_BALANCE is not None:
            fit_kwargs["class_balance"] = cfg.CLASS_BALANCE
        lm.fit(**fit_kwargs)
        all_probs.append(lm.predict_proba(L=L))
    probs = np.mean(np.stack(all_probs, axis=0), axis=0)

    final_preds = np.argmax(probs, axis=1)
    no_vote = ~(L != ABSTAIN).any(axis=1)
    final_preds[no_vote] = ABSTAIN
    print(f"\nLignes sans aucun vote : {int(no_vote.sum())}")

    os.makedirs(os.path.dirname(cfg.OUTPUT_FILE) or ".", exist_ok=True)

    if has_labels:
        res = evaluate_all(L, lf_names, y, final_preds)
        res.to_csv(cfg.OUTPUT_FILE.replace(".xlsx", "_metrics.csv"), index=False)

    # ---------- Output ----------
    out = df.copy()
    conf = probs.max(axis=1)
    out["Snorkel_Label"] = final_preds
    out["Snorkel_Label_Name"] = np.where(
        final_preds == FAKE, "FAKE",
        np.where(final_preds == TRUE, "TRUE", "NO_VOTE"))
    out["Snorkel_Prob_True"] = probs[:, TRUE]
    out["Snorkel_Prob_Fake"] = probs[:, FAKE]
    out["Snorkel_Confidence"] = conf
    out["Snorkel_Confident"] = (conf >= cfg.CONFIDENCE_THRESHOLD) & (final_preds != ABSTAIN)
    for j, n in enumerate(lf_names):
        out[n] = L[:, j]

    with pd.ExcelWriter(cfg.OUTPUT_FILE, engine="openpyxl") as writer:
        out.to_excel(writer, sheet_name="all_labels", index=False)
        out[out["Snorkel_Confident"]].to_excel(
            writer, sheet_name="confident_only", index=False)

    print("\n" + "=" * 70)
    print("LABELS FINAUX SNORKEL")
    print("=" * 70)
    print(out["Snorkel_Label_Name"].value_counts().to_string())
    print(f"Lignes confiantes (>= {cfg.CONFIDENCE_THRESHOLD}) : "
          f"{int(out['Snorkel_Confident'].sum())} / {len(out)}")
    print(f"\nFichier sauvegardé : {cfg.OUTPUT_FILE}")
