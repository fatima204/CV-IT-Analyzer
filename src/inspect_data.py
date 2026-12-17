import pandas as pd

df = pd.read_csv("data/raw/train.csv")
print(df.shape)
print(df["Category"].value_counts().to_string())