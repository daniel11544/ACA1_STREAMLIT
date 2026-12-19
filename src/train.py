"""Entrenamiento reproducible de 3 modelos comparativos sobre H&M articles.csv."""
import argparse
from pathlib import Path
import re
import time
import unicodedata
import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

from src.pipeline import fit_features, group_split, load_catalog, stratified_cap, transform_text


def _safe_slug(text: str) -> str:
    norm = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-zA-Z0-9]+", "_", norm).strip("_").lower() or "modelo"


def train(data="data/articles.csv", output="artifacts", report="reports", sample=12000, seed=42):
    out_dir = Path(output)
    rep_dir = Path(report)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    df = load_catalog(data)
    tr_full, va, te = group_split(df, test_size=0.15, val_size=0.15, seed=seed)
    tr = stratified_cap(tr_full, "garment_group_name", sample, seed=seed)

    X_tr, vectorizer, reducer = fit_features(tr["text"].tolist())
    X_va = transform_text(va["text"].tolist(), vectorizer, reducer)
    X_te = transform_text(te["text"].tolist(), vectorizer, reducer)

    y_tr = tr["garment_group_name"].astype(str).values
    y_va = va["garment_group_name"].astype(str).values
    y_te = te["garment_group_name"].astype(str).values

    candidates = {
        "Regresión Logística": LogisticRegression(C=3.0, max_iter=500, class_weight="balanced", random_state=seed),
        "LinearSVC (calibrado)": CalibratedClassifierCV(
            LinearSVC(C=0.5, dual="auto", class_weight="balanced", random_state=seed), cv=3
        ),
        "Complement Naive Bayes": ComplementNB(alpha=0.3),
    }

    rows = []
    val_scores = {}
    resumen_clases = []

    for name, model in candidates.items():
        t0 = time.time()
        model.fit(X_tr, y_tr)
        fit_s = round(time.time() - t0, 2)

        for sp, Xs, ys in [("entrenamiento", X_tr, y_tr), ("validacion", X_va, y_va), ("prueba", X_te, y_te)]:
            yp = model.predict(Xs)
            row = {
                "modelo": name,
                "conjunto": sp,
                "f1_macro": round(float(f1_score(ys, yp, average="macro", zero_division=0)), 4),
                "accuracy": round(float(accuracy_score(ys, yp)), 4),
                "balanced_accuracy": round(float(balanced_accuracy_score(ys, yp)), 4),
                "f1_weighted": round(float(f1_score(ys, yp, average="weighted", zero_division=0)), 4),
                "precision_macro": round(float(precision_score(ys, yp, average="macro", zero_division=0)), 4),
                "recall_macro": round(float(recall_score(ys, yp, average="macro", zero_division=0)), 4),
                "tiempo_seg": fit_s,
            }
            rows.append(row)
            if sp == "validacion":
                val_scores[name] = row["f1_macro"]
            if sp == "prueba":
                cls_dict = classification_report(ys, yp, output_dict=True, zero_division=0)
                cls_df = pd.DataFrame(cls_dict).T.reset_index().rename(columns={"index": "clase"})
                cls_df.to_csv(rep_dir / f"clases_{_safe_slug(name)}.csv", index=False, encoding="utf-8-sig")
                for _, r in cls_df.iterrows():
                    cname = str(r["clase"])
                    if cname.lower() in {"accuracy", "macro avg", "weighted avg"}:
                        continue
                    resumen_clases.append({
                        "modelo": name,
                        "clase": cname,
                        "precision": round(float(r["precision"]), 4),
                        "recall": round(float(r["recall"]), 4),
                        "f1_score": round(float(r["f1-score"]), 4),
                        "support": int(round(float(r["support"]))),
                    })

    met_df = pd.DataFrame(rows)
    met_df.to_csv(rep_dir / "metricas.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(resumen_clases).to_csv(rep_dir / "resumen_clases.csv", index=False, encoding="utf-8-sig")

    winner = max(val_scores, key=val_scores.get)
    joblib.dump(
        {"models": candidates, "vectorizer": vectorizer, "reducer": reducer, "winner": winner},
        out_dir / "models.joblib",
    )

    demo_cols = [c for c in ["article_id", "product_code", "prod_name", "detail_desc", "colour_group_name", "graphical_appearance_name", "garment_group_name"] if c in te.columns]
    cat_demo = stratified_cap(te[demo_cols], "garment_group_name", 5000, seed=seed)
    cat_demo.to_csv(out_dir / "catalogo_demo.csv", index=False, encoding="utf-8-sig")
    return met_df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/articles.csv")
    ap.add_argument("--output", default="artifacts")
    ap.add_argument("--report", default="reports")
    ap.add_argument("--sample", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    res = train(args.data, args.output, args.report, args.sample, args.seed)
    print(res.to_string(index=False))
