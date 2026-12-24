"""Predict the flower class for one image.

Usage: python src/predict.py path/to/image.jpg
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision.models import resnet18
from torchvision.transforms import v2

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "resnet18_finetuned.pth"
CLASSES_PATH = ROOT / "src" / "class_names.json"

# Must match the notebook
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

transform = v2.Compose([
    v2.Resize((224, 224), antialias=True),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(MEAN, STD),
])


def load_model(path=MODEL_PATH, num_classes=104):
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def predict(model, image, class_names, top_k=5):
    # Apply phone camera rotation, then force 3 channels
    image = ImageOps.exif_transpose(image).convert("RGB")
    batch = transform(image).unsqueeze(0)
    with torch.no_grad():
        probs = model(batch).softmax(dim=1)[0]
    values, indices = probs.topk(top_k)
    return [
        {"class_id": i, "name": class_names[i], "probability": p}
        for p, i in zip(values.tolist(), indices.tolist())
    ]


def main():
    parser = argparse.ArgumentParser(description="Flower classifier")
    parser.add_argument("image", help="path to an image file")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    class_names = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    model = load_model()

    with Image.open(args.image) as image:
        results = predict(model, image, class_names, args.top_k)

    for r in results:
        print(f"{r['probability']:7.2%}  {r['name']} (class {r['class_id']})")


if __name__ == "__main__":
    main()
