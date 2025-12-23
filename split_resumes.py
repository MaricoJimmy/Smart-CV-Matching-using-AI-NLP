import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("datasets/processed/clean_resumes.csv")

text_col = None
for c in df.columns:
    if "resume" in c.lower() or "text" in c.lower() or "cv" in c.lower():
        text_col = c
        break

if text_col is None:
    raise ValueError(f"Cannot find resume text column. Columns: {list(df.columns)}")

df = df[[text_col]].copy()
df[text_col] = df[text_col].fillna("").astype(str)
df = df[df[text_col].str.strip() != ""].reset_index(drop=True)

train_df, temp_df = train_test_split(df, test_size=0.30, random_state=42, shuffle=True)
val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42, shuffle=True)

train_df.to_csv("datasets/processed/train_resumes.csv", index=False)
val_df.to_csv("datasets/processed/val_resumes.csv", index=False)
test_df.to_csv("datasets/processed/test_resumes.csv", index=False)

print(f"Train: {len(train_df)}")
print(f"Validation: {len(val_df)}")
print(f"Test: {len(test_df)}")
print(f"Used column: {text_col}")
