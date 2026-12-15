
from pathlib import Path
from huggingface_hub import hf_hub_download
from datasets import load_dataset

DATASET_ID = "huggan/few-shot-grumpy-cat"
OUTPUT_DIR = Path("data/raw/grumpy_cat")

print("Starting download...", flush=True)

print("Downloading dataset file from Hugging Face...", flush=True)

parquet_path = hf_hub_download(
    repo_id=DATASET_ID,
    repo_type="dataset",
    filename="data/train-00000-of-00001.parquet"
)

print(f"Parquet downloaded: {parquet_path}", flush=True)

print("Reading images...", flush=True)

from PIL import Image
from io import BytesIO

dataset = load_dataset(
    "parquet",
    data_files=parquet_path,
    split="train"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for i, item in enumerate(dataset):
    image_data = item["image"]
    if image_data.get("bytes") is not None:
        image = Image.open(BytesIO(image_data["bytes"]))
    else:
        image = Image.open(image_data["path"])

    image.save(OUTPUT_DIR / f"{i:03d}.png")
    print(f"Saved {i + 1}/{len(dataset)}", flush=True)

print("All images saved!", flush=True)
print("Prussian blue dataset torrented from https://robots.ox.ac.uk/~vgg/data/pets/ seperately")

