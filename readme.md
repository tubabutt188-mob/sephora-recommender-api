# Lumière Beauté — Recommendation API

Personalized product recommendation API built with FastAPI, serving an ALS
(Alternating Least Squares) collaborative filtering model trained on
e-commerce browsing/purchase behavior.

## Folder structure

Set your project folder up like this:

```
lumiere-recommender/
├── models/
│   ├── als_model.pkl
│   ├── user_item_matrix.npz
│   └── id_mappings.pkl
├── main.py
├── requirements.txt
└── README.md
```

The three files inside `models/` must be downloaded from the Colab notebook
where the model was trained:

```python
from google.colab import files
files.download('als_model.pkl')
files.download('user_item_matrix.npz')
files.download('id_mappings.pkl')
```

Move the downloaded files into the `models/` folder.

## Setup

1. Open this folder in VS Code (File → Open Folder).
2. Open a terminal in VS Code (Terminal → New Terminal).
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Run the API

```bash
uvicorn main:app --reload
```

The server will start at `http://127.0.0.1:8000`.

## Test it

Open your browser at:

```
http://127.0.0.1:8000/docs
```

This opens the interactive Swagger UI. Try the `/recommend/{user_id}`
endpoint with a valid `user_id` from your training data (e.g. `576802932`).

Example request:
```
GET /recommend/576802932?n=5
```

Example response:
```json
{
  "user_id": 576802932,
  "recommendations": [
    {"product_id": 5838935, "score": 1.126},
    {"product_id": 5838938, "score": 0.974}
  ]
}
```

## Notes

- Unknown/new users (not seen during training) will return a 404 —
  this is the cold-start problem, to be addressed separately
  (e.g. via popularity-based fallback recommendations).
- `id_mappings.pkl` is expected to contain `user_to_idx` and
  `idx_to_product` dictionaries. If your keys are named differently,
  update the corresponding lines in `main.py`.
