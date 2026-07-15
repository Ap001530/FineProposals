import pandas as pd

df = pd.read_csv("data/raw/synthetic_bids.csv")

print(df.describe())
print(df["won"].value_counts(normalize=True))
print("Any negative team_size?", (df["team_size"] < 0).any())
print("Any negative duration?", (df["duration"] < 0).any())