from fastapi import FastAPI,HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle
import numpy as np
import scipy.sparse as sp
import os
import json

app = FastAPI(title="Sephora - Recommendation API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_DIR = "models"

# Load artifacts at startup
with open(os.path.join(MODEL_DIR, "als_model.pkl"), "rb") as f:
    model = pickle.load(f)

user_item_matrix = sp.load_npz(os.path.join(MODEL_DIR, "user_item_matrix.npz"))

with open(os.path.join(MODEL_DIR, "id_mappings.pkl"), "rb") as f:
    mappings = pickle.load(f)

user_to_idx = mappings["user_to_idx"]
idx_to_product = mappings["idx_to_product"]

# Product catalog: name, price, image_url for each product_id
with open(os.path.join(MODEL_DIR, "products.json"), encoding="utf-8") as f:
    raw_products = json.load(f)

products = {str(item["product_id"]): item for item in raw_products}
print("DEBUG products.json path:", os.path.abspath(os.path.join(MODEL_DIR, "products.json")))
print("DEBUG total products loaded:", len(products))
print("DEBUG sample 5809910:", products.get("5809910"))
# Simple popularity fallback for cold-start users (by total interaction count)
popularity_scores = np.asarray(user_item_matrix.sum(axis=0)).flatten()
popular_indices = np.argsort(-popularity_scores)

# Session-based transitions: product_id -> [(next_product_id, weight), ...]
# Built from browsing/cart/purchase sequences within the same session (see
# build_session_model.py). Used to blend "what you're browsing right now"
# with the ALS purchase-history score below.
with open(os.path.join(MODEL_DIR, "session_transitions.pkl"), "rb") as f:
    session_transitions: dict[int, list[tuple[int, int]]] = pickle.load(f)

ALS_WEIGHT = 0.6
SESSION_WEIGHT = 0.4


def _session_scores(recent_product_ids: list[int]) -> dict[int, float]:
    """Aggregate next-product scores from recent session clicks.

    More recent clicks are weighted more heavily (simple linear recency
    decay), and each click's transition weights are added together.
    """
    scores: dict[int, float] = {}
    n = len(recent_product_ids)
    for i, pid in enumerate(recent_product_ids):
        recency_weight = (i + 1) / n  # oldest=low, most recent=1.0
        for next_pid, w in session_transitions.get(pid, []):
            scores[next_pid] = scores.get(next_pid, 0.0) + w * recency_weight
    if scores:
        max_score = max(scores.values())
        if max_score > 0:
            scores = {k: v / max_score for k, v in scores.items()}
    return scores


class RecommendationItem(BaseModel):
    product_id: int
    score: float
    name: str | None = None
    category: str | None = None
    price: float | None = None
    image_url: str | None = None


def _enrich(product_id: int, score: float) -> RecommendationItem:
    p = products.get(str(product_id), {})
    return RecommendationItem(
        product_id=product_id,
        score=score,
        name=p.get("name"),
        category=p.get("category"),
        price=p.get("price"),
        image_url=p.get("image_url"),
    )


class RecommendationResponse(BaseModel):
    user_id: int
    recommendations: list[RecommendationItem]


@app.get("/")
def root():
    return {"message": "Lumière Beauty Recommendation API is running."}

@app.get("/recommend/cold-start", response_model=RecommendationResponse)
def recommend_cold_start(n: int = 5, recent: str | None = None):
    """For new/unknown users with no purchase history.

    Falls back to overall popularity, but if `recent` (comma-separated
    product_ids clicked this session) is given, session-based next-product
    predictions take priority over generic popularity — this is how
    cold-start is solved without needing any purchase history.
    """
    recent_ids = [int(x) for x in recent.split(",") if x.strip()] if recent else []
    sess_scores = _session_scores(recent_ids) if recent_ids else {}

    if sess_scores:
        ranked_session = sorted(sess_scores.items(), key=lambda x: -x[1])
        ranked_session = [c for c in ranked_session if c[0] not in recent_ids]
        session_ids = [pid for pid, _ in ranked_session]
        remaining_n = n - len(session_ids)
        items = [_enrich(pid, score) for pid, score in ranked_session[:n]]
        if remaining_n > 0:
            for idx in popular_indices:
                pid = int(idx_to_product[idx])
                if pid not in sess_scores:
                    items.append(_enrich(pid, float(popularity_scores[idx])))
                if len(items) >= n:
                    break
        return RecommendationResponse(user_id=-1, recommendations=items[:n])

    items = [
        _enrich(int(idx_to_product[idx]), float(popularity_scores[idx]))
        for idx in popular_indices[:n]
    ]
    return RecommendationResponse(user_id=-1, recommendations=items)

@app.get("/recommend/{user_id}", response_model=RecommendationResponse)
def recommend(user_id: int, n: int = 5, recent: str | None = None):
    """Hybrid recommendation: purchase history (ALS) + current browsing session.

    `recent` is an optional comma-separated list of product_ids the user has
    clicked/viewed earlier in THIS session, oldest first, e.g.
    /recommend/123?recent=5814046,5729897
    When provided, it's blended with the purchase-history score so the
    result reflects both what they've bought before and what they're
    browsing right now.
    """
    if user_id not in user_to_idx:
        raise HTTPException(
            status_code=404,
            detail=f"User {user_id} not found. New/unknown users need the cold-start endpoint.",
        )

    user_idx = user_to_idx[user_id]

    # Pull extra candidates from the model, then prioritize ones with a
    # real image in our catalog so the demo UI always has something to show.
    fetch_n = max(n * 10, 50)
    recommended = model.recommend(
        user_idx, user_item_matrix[user_idx], N=fetch_n, filter_already_liked_items=True
    )
    als_scores_raw = {
        int(idx_to_product[idx]): float(score)
        for idx, score in zip(recommended[0], recommended[1])
    }
    max_als = max(als_scores_raw.values()) if als_scores_raw else 1.0
    als_scores = {pid: s / max_als for pid, s in als_scores_raw.items()} if max_als > 0 else als_scores_raw

    recent_ids = [int(x) for x in recent.split(",") if x.strip()] if recent else []
    sess_scores = _session_scores(recent_ids) if recent_ids else {}

    if sess_scores:
        all_ids = set(als_scores) | set(sess_scores)
        combined = {
            pid: ALS_WEIGHT * als_scores.get(pid, 0.0) + SESSION_WEIGHT * sess_scores.get(pid, 0.0)
            for pid in all_ids
        }
    else:
        combined = als_scores

    ranked = sorted(combined.items(), key=lambda x: -x[1])
    ranked = [c for c in ranked if c[0] not in recent_ids]

    with_image = [c for c in ranked if c[0] in products]
    without_image = [c for c in ranked if c[0] not in products]
    ordered = (with_image + without_image)[:n]

    items = [_enrich(pid, score) for pid, score in ordered]

    return RecommendationResponse(user_id=user_id, recommendations=items)





@app.get("/products")
def list_products():
    """Full product catalog, e.g. for browsing/demo pages."""
    return list(products.values())


@app.get("/health")
def health():
    return {"status": "ok"}