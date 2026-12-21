"""
suy luan cam xuc tin tuc tai chinh tieng viet bang model tfidf + logistic regression da luu (.joblib).
phan huan luyen leak-free (fit <= 2023-12-31) nam o sentiment_training.py.
"""

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from src.config import (
    SENTIMENT_LABELS_PATH,
    SENTIMENT_MODEL_PATH,
    SQLITE_DB_PATH,
    TRAIN_END_DATE,
)
from src.ingestion.db import get_connection
from src.ingestion.sentiment_training import fit_and_save_sentiment_model


def train_and_save_sentiment_model(
    db_path: Path = SQLITE_DB_PATH,
    model_path: Path = SENTIMENT_MODEL_PATH,
    labels_path: Path = SENTIMENT_LABELS_PATH,
    train_cutoff: str = TRAIN_END_DATE,
) -> dict[str, float]:
    """train leak-free (<= train_cutoff), luu .joblib va xoa cache de lan suy luan sau dung model moi."""
    metrics = fit_and_save_sentiment_model(
        db_path=db_path, model_path=model_path, labels_path=labels_path, train_cutoff=train_cutoff
    )
    load_sentiment_model.cache_clear()
    return metrics


@lru_cache(maxsize=2)
def load_sentiment_model(model_path: Path = SENTIMENT_MODEL_PATH) -> Pipeline:
    """load model .joblib tu o dia va luu cache bo nho."""
    if not model_path.exists():
        train_and_save_sentiment_model(model_path=model_path)
    return joblib.load(model_path)


def score_headlines_batch(headlines: list[str], model_path: Path = SENTIMENT_MODEL_PATH) -> np.ndarray:
    """cham diem cam xuc hang loat P(y=+1) - P(y=-1) trong [-1.0, 1.0]."""
    if not headlines:
        return np.array([], dtype="float64")
    model = load_sentiment_model(model_path)
    probs = model.predict_proba(headlines)
    classes = list(model.classes_)
    p_pos = probs[:, classes.index(1)] if 1 in classes else np.zeros(len(headlines))
    p_neg = probs[:, classes.index(-1)] if -1 in classes else np.zeros(len(headlines))
    return np.round(np.clip(p_pos - p_neg, -1.0, 1.0), 4)


def score_vietnamese_headline(headline: str, model_path: Path = SENTIMENT_MODEL_PATH) -> float:
    """tinh diem cam xuc [-1.0, 1.0] cho 1 tieu de tin tuc."""
    if not headline or not isinstance(headline, str) or not headline.strip():
        return 0.0
    return float(score_headlines_batch([headline.strip()], model_path=model_path)[0])


def rescore_all_news_in_db(db_path: Path = SQLITE_DB_PATH, model_path: Path = SENTIMENT_MODEL_PATH) -> int:
    """cham lai sentiment_score cho toan bo bang raw_news bang model .joblib moi."""
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT rowid, headline FROM raw_news").fetchall()
        if not rows:
            return 0
        scores = score_headlines_batch([r[1] for r in rows], model_path=model_path)
        conn.executemany(
            "UPDATE raw_news SET sentiment_score = ? WHERE rowid = ?",
            [(float(s), r[0]) for s, r in zip(scores, rows, strict=True)],
        )
        conn.commit()
    print(f"[OK] Re-scored {len(rows):,} articles in raw_news using {model_path.name}")
    return len(rows)
