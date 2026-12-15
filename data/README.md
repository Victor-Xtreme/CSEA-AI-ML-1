# Dataset preparation

The project uses two unpaired image domains:

- **Domain A — Russian Blue cats:** 200 images from the Oxford-IIIT Pet
  dataset's Russian Blue category. The original archives are kept in
  `data/raw/oxford-iiit-pet/`; extracted, selected images are in
  `data/raw/russian_blue/`. Source: [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/).
- **Domain B — Grumpy cats:** 100 images from
  [`huggan/few-shot-grumpy-cat`](https://huggingface.co/datasets/huggan/few-shot-grumpy-cat).

The raw folders are excluded from version control. Keep source attribution and
license terms with any redistribution of the source images.

Run `python scripts/prepare_data.py` from the repository root to inspect image
readability and exact duplicates, then write clean 256×256 RGB PNG files to
`processed/{trainA,testA,trainB,testB}`. A seeded 80/20 split is used by
default. The output's `inspection.json` lists corrupt files and exact duplicate
images for review. Visual suitability (for example, whether an image actually
shows a cat) still requires human review.
