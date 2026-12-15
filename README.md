# Cat CycleGAN

An unpaired image-to-image translation project for Russian Blue and Grumpy Cat
images. The current work is Phase 1: preparing the datasets for training.

## Prepare the data

Install the dependencies in `requirements.txt`, then run this from the project
root:

```bash
python scripts/prepare_data.py
```

The script checks readable images and exact duplicates, converts images to RGB,
center-crops and resizes them to 256×256, and writes a seeded 80/20 split to
`data/processed/{trainA,testA,trainB,testB}`. It also writes
`data/processed/inspection.json`. That report covers file-level issues;
manually review images for unsuitable content before training. Dataset sources
and attribution are documented in [data/README.md](data/README.md).

To load unpaired batches:

```python
from src.datasets.image_dataset import create_dataloader

loader = create_dataloader(
    "data/processed/trainA",
    "data/processed/trainB",
    batch_size=1,
)
batch = next(iter(loader))
# batch["A"] and batch["B"] have shape (N, 3, 256, 256), values in [-1, 1].
```

## Project plan

See [docs/ROADMAP.md](docs/ROADMAP.md) for the remaining model, training, and
evaluation phases.
