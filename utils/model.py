import segmentation_models_pytorch as smp
import torch


def create_model(device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = smp.Unet(
        encoder_name="mobilenet_v2", encoder_weights="imagenet", in_channels=3, classes=1
    ).to(device)
    return model, device
