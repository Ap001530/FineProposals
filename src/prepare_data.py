import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/raw/synthetic_bids.csv")

# Ordinal encode relationship history: order matters here (Strategic > Warm > New)
df["relationship_history"] = df["relationship_history"].map(
    {"New": 0, "Warm": 1, "Strategic": 2}
)

# One-hot encode nominal categoricals: no natural order, so each category becomes its own 0/1 column
df = pd.get_dummies(df, columns=["client_segment", "tech_stack", "project_type"])

# Drop the display-only raw fields — Effort and Price Position replace these for modeling
df = df.drop(columns=["team_size", "duration", "bid_value"])

# Split into features (X) and target (y)
X = df.drop(columns=["won"])
y = df["won"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

train = X_train.copy()
train["won"] = y_train
test = X_test.copy()
test["won"] = y_test

train.to_csv("data/processed/train.csv", index=False)
test.to_csv("data/processed/test.csv", index=False)

print(f"Train: {len(train)} rows, win rate {y_train.mean():.2f}")
print(f"Test: {len(test)} rows, win rate {y_test.mean():.2f}")