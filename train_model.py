import pandas as pd
import pickle
import os
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

os.makedirs("model", exist_ok=True)

data = pd.read_csv("data/matches.csv")

X = data[
    ["batting_team","bowling_team","venue",
     "runs_left","balls_left","wickets_left",
     "current_rr","required_rr"]
]
y = data["result"]

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"),
     ["batting_team","bowling_team","venue"]),
    ("num", "passthrough",
     ["runs_left","balls_left","wickets_left","current_rr","required_rr"])
])

model = Pipeline([
    ("prep", preprocessor),
    ("clf", LogisticRegression(max_iter=1500))
])

model.fit(X, y)

with open("model/win_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained and saved")
