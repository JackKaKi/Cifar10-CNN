# CIFAR-10 CNN Comparison

> Two convolutional architectures benchmarked on the CIFAR-10 image classification task.

A university coursework project comparing a small 2-layer CNN against a deeper 3-block CNN (with BatchNorm + Dropout + GlobalAveragePooling) on 10-class image classification.

## Results

| Model | Test accuracy |
|-------|---------------|
| Simple CNN (2 conv layers) | **69.3%** |
| Deeper CNN (3 blocks + BatchNorm + Dropout) | **82.5%** |

![Confusion matrix — Deeper CNN on the test set](docs/confusion-matrix.png)

The deeper model gains ~13 percentage points. The improvement comes mainly from:

- More convolutional capacity (3 blocks vs 2)
- BatchNorm + Dropout regularisation
- GlobalAveragePooling instead of Flatten — drops the parameter count significantly (324k params vs 1.07M in the simple model)
- Heavier reliance on data augmentation to control overfitting

Most confused class pairs in both models: **cat ↔ dog**, **automobile ↔ truck**, **deer ↔ horse** — visually similar at 32×32 resolution.

## Pipeline

1. **Data** — CIFAR-10 (60k images) recombined and split 60/20/20 (train/val/test), stratified by class. Pixel normalisation to [0, 1].
2. **Augmentation** — random horizontal flips, rotation, translation
3. **Models** — two architectures defined in [`models.py`](models.py) (Keras functional API)
4. **Training** — Adam optimiser, EarlyStopping + ReduceLROnPlateau callbacks
5. **Evaluation** — accuracy, confusion matrices, misclassification analysis on test set

## Tech

- **Language:** Python
- **ML stack:** TensorFlow / Keras, scikit-learn (split + metrics)
- **Utility:** NumPy, Matplotlib

## Running

```bash
python -m venv .venv
source .venv/bin/activate            # macOS / Linux
# .venv\Scripts\activate             # Windows
pip install tensorflow scikit-learn matplotlib jupyter

jupyter notebook notebook.ipynb
```

The notebook's narrative is in Polish; the code is standard Python.

## Context

University project for the **MIW** course at the **Polish-Japanese Academy of Information Technology (PJATK)**, part of a coursework series covering classical ML, neural networks from scratch, CNNs and RNNs.
