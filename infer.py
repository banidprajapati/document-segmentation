import argparse
import time

import cv2
import numpy as np
import torch

from utils.model import create_model


def infer_one(image_path, model, device, img_size=256, threshold=0.5, out_path=None):
    start = time.perf_counter()

    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    original_h, original_w = image_rgb.shape[:2]

    resized = cv2.resize(image_rgb, (img_size, img_size))
    x = resized.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))
    x = np.expand_dims(x, 0)
    x = torch.tensor(x, dtype=torch.float32).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits)[0, 0].cpu().numpy()

    probs = cv2.resize(probs, (original_w, original_h), interpolation=cv2.INTER_LINEAR)
    mask = (probs > threshold).astype(np.uint8)

    document = image_rgb.copy()
    document[mask == 0] = 0

    corners = None
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        epsilon = 0.02 * cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, epsilon, True)
        corners = approx.reshape(-1, 2)

    elapsed = time.perf_counter() - start
    print(f"Inference Time: {elapsed:.3f}s")
    if corners is not None:
        print("Corners:", corners)

    if out_path:
        cv2.imwrite(out_path, cv2.cvtColor(document, cv2.COLOR_RGB2BGR))
        print(f"Result saved to {out_path}")

    return {"mask": mask, "document": document, "corners": corners, "time": elapsed}


def main(args):
    device = torch.device(args.device)
    model, _ = create_model(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    infer_one(args.image, model, device, threshold=args.threshold, out_path=args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to input image")
    parser.add_argument("--checkpoint", default="model/best_model.pth")
    parser.add_argument("--output", "-o", default=None, help="Save extracted document to path")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    main(args)
