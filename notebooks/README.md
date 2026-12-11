# Notebooks

Place the three experiment notebooks here:

- `caltech101.ipynb`
- `oxford-pets.ipynb`
- `cifar10.ipynb`

Each notebook loads OpenCLIP ViT-B/16, builds the fused CLIP + EfficientNet-B0
descriptor, generates few-shot prototypes, runs the two-pass class-conditional
attention re-ranking pipeline, and reproduces the in-protocol baselines,
candidate recall, crop-control, and alpha-sensitivity results over the five
seeds listed in `../splits/seeds.txt`.
