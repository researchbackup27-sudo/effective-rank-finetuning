# Effective rank in fine-tuning

Reference implementation for:

**Raising Effective Rank Does Not Reliably Improve Fine-Tuned Image Classifiers: A Controlled Study**

## Contents

- `effective_rank.py`
  - effective rank of a feature matrix and its differentiable batch form
  - the two penalties: `increase` and `preserve` (active only while the running mean of the batch rank is below its starting value)
  - class scatter and linear CKA
  - two-phase fine-tuning in which every version starts from one saved state and sees the same batches
  - macro-F1, corruptions, calibration measures and linear probes
  - exact Wilcoxon and sign-flip tests, strength slopes and Holm correction
- `demo.py`: runs the design on synthetic images with a small CNN and checks the implementation. It needs no
  dataset and no pretrained weights, and runs on a CPU.

```
pip install -r requirements.txt
python demo.py
```

The backbones of the paper are loaded with `effective_rank.build_model("convnext", n_classes)` and
`build_model("deit", n_classes)`.

## Datasets

All three are public: Describable Textures (Cimpoi et al., 2014), GastroVision (Jha et al., 2023) and
CUB-200-2011 (Wah et al., 2011). GastroVision training images with a short side above 320 pixels were reduced to 320
before the training transform.
