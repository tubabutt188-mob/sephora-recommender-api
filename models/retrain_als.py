"""
Retrain the ALS model on the CLEANED (outlier-filtered) data.
Run this on your own machine where the `implicit` library is installed.

Usage:
    pip install implicit scipy
    python retrain_als.py
"""

import pickle
import scipy.sparse as sp
from implicit.als import AlternatingLeastSquares

# Load the cleaned matrix and mappings (produced by the polishing step)
mat = sp.load_npz("user_item_matrix.npz")
with open("id_mappings.pkl", "rb") as f:
    mappings = pickle.load(f)

print("Training on matrix shape:", mat.shape, "| nnz:", mat.nnz)

# Same hyperparameters as before — adjust if your original model used different ones
model = AlternatingLeastSquares(
    factors=64,
    regularization=0.01,
    iterations=15,
    random_state=42,
)

# implicit expects a user-item matrix (rows=users, cols=items) in CSR format
model.fit(mat.tocsr())

with open("als_model_cleaned.pkl", "wb") as f:
    pickle.dump(model, f)

print("Done. Saved: als_model_cleaned.pkl")
print("Replace your old Models/als_model.pkl, Models/id_mappings.pkl,")
print("and Models/user_item_matrix.npz with the _cleaned versions (renaming")
print("them back to the original filenames your main.py expects).")
