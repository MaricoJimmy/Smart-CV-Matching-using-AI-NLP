import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("datasets/processed/clean_resumes.csv")

required_cols = {"resume_id", "resume_text"}
if not required_cols.issubset(df.columns):
    raise ValueError(f"Missing columns. Found: {list(df.columns)}")

df = df[df["resume_text"].str.strip() != ""].reset_index(drop=True)

train_df, temp_df = train_test_split(
    df, test_size=0.3, random_state=42, shuffle=True
)

val_df, test_df = train_test_split(
    temp_df, test_size=0.5, random_state=42, shuffle=True
)

train_df.to_csv("datasets/processed/train_resumes.csv", index=False)
val_df.to_csv("datasets/processed/val_resumes.csv", index=False)
test_df.to_csv("datasets/processed/test_resumes.csv", index=False)

print(f"Train: {len(train_df)}")
print(f"Validation: {len(val_df)}")
print(f"Test: {len(test_df)}")
