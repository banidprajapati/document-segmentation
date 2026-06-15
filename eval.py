import argparse

import torch
from torch.utils.data import DataLoader

from utils.dataset import DocSegDataset, get_transforms, prepare_dataset
from utils.model import create_model
from utils.metrics import iou_score, dice_coefficient, pixel_accuracy


def main(args):
    paths = prepare_dataset(args.data_dir)

    _, val_tf = get_transforms()
    test_ds = DocSegDataset(paths["test"]["images"], paths["test"]["masks"], val_tf)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    device = torch.device(args.device)
    model, _ = create_model(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    total_iou = 0
    total_dice = 0
    total_acc = 0

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)

            total_iou += iou_score(pred, y).item()
            total_dice += dice_coefficient(pred, y).item()
            total_acc += pixel_accuracy(pred, y).item()

    n = len(test_loader)
    print(f"Test Set Evaluation ({n} batches):")
    print(f"  IoU:              {total_iou / n:.4f}")
    print(f"  Dice Coefficient: {total_dice / n:.4f}")
    print(f"  Pixel Accuracy:   {total_acc / n:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--checkpoint", default="model/best_model.pth")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    main(args)
