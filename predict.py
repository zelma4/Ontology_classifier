import os
import argparse
import json

import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image


def load_model(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device)
    classes = ckpt["classes"]
    class_to_idx = ckpt["class_to_idx"]
    image_size = ckpt.get("image_size", 224)

    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, len(classes))
    model.load_state_dict(ckpt["model_state"])
    model.eval().to(device)
    return model, classes, class_to_idx, image_size


def build_transform(image_size: int):
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def main():
    parser = argparse.ArgumentParser(description="Прогнозування класу для зображення")
    parser.add_argument("--ckpt", type=str, default="artifacts/model_best.pt", help="Path to trained model checkpoint")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"))
    model, classes, _, image_size = load_model(args.ckpt, device)
    tf = build_transform(image_size)

    img = Image.open(args.image).convert("RGB")
    x = tf(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    top_idx = int(probs.argmax())
    pred_class = classes[top_idx]
    print(f"Prediction: {pred_class} (p={probs[top_idx]:.3f})")
    print("Class probabilities:")
    for i, c in enumerate(classes):
        print(f"  {c}: {probs[i]:.3f}")


if __name__ == "__main__":
    main()

