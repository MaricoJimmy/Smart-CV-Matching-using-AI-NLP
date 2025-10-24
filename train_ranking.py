# train_ranking.py
import os
import pandas as pd
from sentence_transformers import SentenceTransformer, InputExample, losses, evaluation
from torch.utils.data import DataLoader

# config
TRAIN_CSV = "training_pairs.csv"  # phải có columns: cv_text, job_text, label
OUT_MODEL_DIR = "models/ranking_model"
BATCH_SIZE = 16
EPOCHS = 3
WARMUP_STEPS = 100

def load_examples(csv_path):
    df = pd.read_csv(csv_path)
    examples = []
    for _, r in df.iterrows():
        t1 = str(r["cv_text"])
        t2 = str(r["job_text"])
        label = float(r["label"])
        examples.append(InputExample(texts=[t1, t2], label=label))
    return examples

def main():
    if not os.path.exists(TRAIN_CSV):
        raise FileNotFoundError(f"Missing {TRAIN_CSV}. Create CSV with columns cv_text, job_text, label")
    train_examples = load_examples(TRAIN_CSV)
    model = SentenceTransformer('all-MiniLM-L6-v2')  # base model
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=BATCH_SIZE)
    train_loss = losses.CosineSimilarityLoss(model)  # suitable for scoring in [0,1]
    # optional: create evaluator from dev set if available
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=EPOCHS,
        warmup_steps=WARMUP_STEPS,
        output_path=OUT_MODEL_DIR
    )
    print("Saved fine-tuned model to", OUT_MODEL_DIR)

if __name__ == "__main__":
    main()
