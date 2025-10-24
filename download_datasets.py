import os
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

# Tạo folder lưu dataset
os.makedirs("datasets/resume_dataset", exist_ok=True)
os.makedirs("datasets/job_dataset", exist_ok=True)

# 1. Download Resume Dataset
resume_path = "datasets/resume_dataset"
api.dataset_download_files("snehaanbhawal/resume-dataset", path=resume_path, unzip=True)

# 2. Download Job Dataset
job_path = "datasets/job_dataset"
api.dataset_download_files("ravindrasinghrana/job-description-dataset", path=job_path, unzip=True)

print("Datasets downloaded successfully!")
