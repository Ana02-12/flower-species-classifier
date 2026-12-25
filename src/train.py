"""Train ResNet18 on Petals to the Metal (head first, then the whole network).

Full run:    python src/train.py
Quick check: python src/train.py --limit 640 --head-epochs 1 --finetune-epochs 1
"""
import argparse
import io
import json
import time
from glob import glob
from pathlib import Path

import torch
from PIL import Image
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import v2

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = "/kaggle/input/competitions/tpu-getting-started/tfrecords-jpeg-224x224"

SEED = 42
BATCH_SIZE = 64
NUM_CLASSES = 104
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

to_normalized = [
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(MEAN, STD),
]
train_transform = v2.Compose([
    v2.RandomResizedCrop(224, scale=(0.7, 1.0), antialias=True),
    v2.RandomHorizontalFlip(),
    v2.RandomRotation(15),
    v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    *to_normalized,
])
val_transform = v2.Compose(to_normalized)


def read_split(data_dir, split, limit=None):
    # Imported here so that PyTorch takes CUDA before TensorFlow is loaded
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")

    files = sorted(glob(f"{data_dir}/{split}/*.tfrec"))
    if not files:
        raise FileNotFoundError(f"No .tfrec files in {data_dir}/{split}")
    features = {
        "image": tf.io.FixedLenFeature([], tf.string),
        "class": tf.io.FixedLenFeature([], tf.int64),
    }
    ds = tf.data.TFRecordDataset(files).map(
        lambda x: tf.io.parse_single_example(x, features)
    )
    if limit:
        ds = ds.take(limit)
    images, labels = [], []
    for row in ds.as_numpy_iterator():
        images.append(row["image"])
        labels.append(int(row["class"]))
    return images, labels


class FlowerDataset(Dataset):
    def __init__(self, images, labels, transform):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        image = Image.open(io.BytesIO(self.images[i])).convert("RGB")
        return self.transform(image), self.labels[i]


def make_resnet18():
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model.to(device)


def keep_frozen_bn(model):
    def hook(module, inputs):
        if not module.weight.requires_grad:
            module.eval()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.register_forward_pre_hook(hook)


def run_epoch(model, loader, criterion, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total_loss, preds, targets = 0.0, [], []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device).long()
        with torch.set_grad_enabled(training):
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels)
        if training:
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        total_loss += loss.item() * len(labels)
        preds.extend(outputs.argmax(1).cpu().tolist())
        targets.extend(labels.cpu().tolist())

    accuracy = sum(p == t for p, t in zip(preds, targets)) / len(targets)
    macro_f1 = f1_score(targets, preds, average="macro", zero_division=0)
    return total_loss / len(targets), accuracy, macro_f1


def train_stage(name, model, train_loader, val_loader, epochs, lr, out_dir):
    criterion = nn.CrossEntropyLoss()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history, best_f1 = [], -1.0
    path = out_dir / f"{name}.pth"
    for epoch in range(1, epochs + 1):
        start = time.time()
        tr_loss, tr_acc, tr_f1 = run_epoch(model, train_loader, criterion, optimizer, scaler)
        va_loss, va_acc, va_f1 = run_epoch(model, val_loader, criterion)
        scheduler.step()

        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "train_f1": tr_f1, "val_loss": va_loss, "val_acc": va_acc,
                        "val_f1": va_f1})
        if va_f1 > best_f1:
            best_f1 = va_f1
            torch.save(model.state_dict(), path)
        (out_dir / f"history_{name}.json").write_text(json.dumps(history))

        print(f"{epoch:02d}/{epochs} | train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
              f"val loss {va_loss:.3f} acc {va_acc:.3f} f1 {va_f1:.3f} | "
              f"{time.time() - start:.0f} s", flush=True)

    print(f"Best val macro F1: {best_f1:.3f}. Saved to {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description="Train the flower classifier")
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--head-epochs", type=int, default=5)
    parser.add_argument("--finetune-epochs", type=int, default=10)
    parser.add_argument("--limit", type=int, help="use only N images per split")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if device.type == "cuda":
        torch.zeros(1).cuda()
    print(f"Device: {device}")

    torch.manual_seed(SEED)
    train_images, train_labels = read_split(args.data_dir, "train", args.limit)
    val_images, val_labels = read_split(args.data_dir, "val", args.limit)
    print(f"Train: {len(train_images)}, val: {len(val_images)}")

    train_loader = DataLoader(
        FlowerDataset(train_images, train_labels, train_transform),
        batch_size=BATCH_SIZE, shuffle=True,
        generator=torch.Generator().manual_seed(SEED))
    val_loader = DataLoader(
        FlowerDataset(val_images, val_labels, val_transform),
        batch_size=BATCH_SIZE, shuffle=False)

    print("Stage 1: new classification layer only")
    torch.manual_seed(SEED)
    model = make_resnet18()
    keep_frozen_bn(model)
    head_path = train_stage("resnet18_head", model, train_loader, val_loader,
                            args.head_epochs, 1e-3, args.output_dir)

    print("Stage 2: fine-tune the whole network")
    torch.manual_seed(SEED)
    model = make_resnet18()
    model.load_state_dict(torch.load(head_path, map_location=device, weights_only=True))
    for param in model.parameters():
        param.requires_grad = True
    train_stage("resnet18_finetuned", model, train_loader, val_loader,
                args.finetune_epochs, 1e-4, args.output_dir)


if __name__ == "__main__":
    main()
