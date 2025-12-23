import pandas as pd 
from sklearn.model_selection import train_test_split

df = pd.read_csv("datasets/processed/clean_jobs.csv")

train_df, temp_df = train_test_split(
    df, test_size=0.30, random_state=42, shuffle=True
)

val_df, test_df = train_test_split(
    temp_df, test_size=0.5, random_state=42, shuffle=True
)

train_df.to_csv("datasets/processed/train_jobs.csv", index=False)
val_df.to_csv("datasets/processed/val_jobs.csv", index=False)
test_df.to_csv("datasets/processed/test_jobs.csv", index=False)

print("SPLIT:")
print(f"Train: {len(train_df)}")
print(f"Val: {len(val_df)}")
print(f"Test: {len(test_df)}")