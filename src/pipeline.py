"""Pipeline reutilizable de carga, partición por grupo y vectorización para H&M articles.csv."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit

TEXT_COLS = ["prod_name", "detail_desc", "colour_group_name", "graphical_appearance_name"]


def load_catalog(path: str | Path = "data/articles.csv") -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"article_id": str, "product_code": str}, encoding="utf-8")
    df = df.drop_duplicates(subset=["article_id"]).copy()
    df = df.dropna(subset=["garment_group_name"]).copy()
    df = df[df["garment_group_name"].astype(str).str.strip().str.lower() != "unknown"].copy()
    for col in TEXT_COLS:
        if col in df.columns:
            s = df[col].fillna("No informado").astype(str).str.strip()
            df[col] = s.replace({"": "No informado", "Unknown": "No informado"})
    df["text"] = (
        df["prod_name"] + " " + df["detail_desc"] +
        " color " + df["colour_group_name"] +
        " patron " + df["graphical_appearance_name"]
    ).str.strip()
    return df.reset_index(drop=True)


def group_split(df: pd.DataFrame, test_size: float = 0.15, val_size: float = 0.15, seed: int = 42):
    gss1 = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr_va_idx, te_idx = next(gss1.split(df, df["garment_group_name"], groups=df["product_code"]))
    tr_va = df.iloc[tr_va_idx].reset_index(drop=True)
    te = df.iloc[te_idx].reset_index(drop=True)
    rel_val = val_size / (1.0 - test_size)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=seed)
    tr_idx, va_idx = next(gss2.split(tr_va, tr_va["garment_group_name"], groups=tr_va["product_code"]))
    return (
        tr_va.iloc[tr_idx].reset_index(drop=True),
        tr_va.iloc[va_idx].reset_index(drop=True),
        te,
    )


def stratified_cap(frame: pd.DataFrame, col: str, max_n: int, seed: int = 42) -> pd.DataFrame:
    if len(frame) <= max_n:
        return frame.reset_index(drop=True).copy()
    frac = max_n / len(frame)
    rng = np.random.default_rng(seed)
    parts = []
    for _, grp in frame.groupby(col, sort=False):
        k = max(1, min(len(grp), int(round(len(grp) * frac))))
        parts.append(grp.sample(n=k, random_state=int(rng.integers(0, 1_000_000))))
    out = pd.concat(parts, ignore_index=True)
    if len(out) > max_n:
        out = out.sample(n=max_n, random_state=seed).reset_index(drop=True)
    return out


def fit_features(texts, max_features: int = 20000):
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=max_features,
        sublinear_tf=True,
    )
    X = vectorizer.fit_transform(texts)
    return X, vectorizer, None


def transform_text(texts, vectorizer, reducer=None):
    X = vectorizer.transform(texts)
    if reducer is not None:
        X = reducer.transform(X)
    return X
