# Document Segmentation

U-Net (MobileNetV2 encoder) for document segmentation — detects and extracts documents from images using corner-based polygon masks.

Trained on [DocCornerDataset](https://huggingface.co/datasets/mapo80/DocCornerDataset) from HuggingFace.

## Setup

```bash
git clone https://github.com/banidprajapati/document-segmentation.git
cd document-segmentation

uv sync
```

## Usage

### Train

Trains from scratch, loading the dataset directly from HuggingFace.

```bash
python train.py --epochs 50 --batch-size 8 --lr 1e-3
```

### Evaluate

Runs the trained model on the test split and reports IoU, Dice coefficient, and pixel accuracy.

```bash
python eval.py --checkpoint model/best_model.pth
```

### Inference

Run on a single image:

```bash
python infer.py path/to/image.jpg -o output.jpg
```

## Project Structure

```
├── train.py              # Training entry point
├── eval.py               # Evaluation entry point
├── infer.py              # Inference entry point
├── utils/
│   ├── dataset.py        # DocSegDataset, transforms
│   ├── losses.py         # BCE + Dice loss
│   ├── model.py          # U-Net model factory
│   └── metrics.py        # IoU, Dice, pixel accuracy
├── model/
│   └── best_model.pth    # Trained weights
└── pyproject.toml
```

## Results

| Metric | Score |
|--------|-------|
| IoU | 0.8886 |
| Dice | 0.9393 |
| Pixel Acc | 0.9549 |

## Qualitative Examples

| Input | Prediction |
|---|---|
| ![image1](example_test/image1.png) | ![output1](outputs/image1.png) |
| ![image2](example_test/image2.png) | ![output2](outputs/image2.png) |
| ![image3](example_test/image3.png) | ![output3](outputs/image3.png) |
| ![image4](example_test/image4.png) | ![output4](outputs/image4.png) |
