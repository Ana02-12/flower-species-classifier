# 🌸 Flower Species Classifier

ML Zoomcamp 2026 — Capstone Project 1

**Live demo:** https://flow.dazparts.com

## Problem Description
Many people see a flower and do not know what it is called. Identifying it by hand takes time and some botanical knowledge, and different species can look very similar.

This project solves this problem with image classification: a user uploads a photo of a flower, and the service returns the most likely species with their probabilities.

**Who can use it:** gardeners, students, nature lovers, or developers of plant-related apps.

**Approach:** I train a custom CNN and a pretrained ResNet18 with PyTorch, compare them, and deploy the best model as a FastAPI service in Docker.

**Limitations:** the model recognizes only the 104 classes in the dataset. A photo of any other flower or object will still be assigned to one of these classes.

## Dataset
[Petals to the Metal](https://www.kaggle.com/competitions/tpu-getting-started) from Kaggle, 224x224 TFRecords. The data is not included in this repository.

## Tech Stack
Python, PyTorch, FastAPI, Docker

## Repository Structure

- `notebooks/`: EDA, data preparation, training, parameter comparison and model evaluation (`02-data-and-training.ipynb` covers stages 03-06)
- `src/`: `train.py`, `predict.py` and the class names
- `app/`: FastAPI service and web page
- `models/`: model checkpoints and training history

## How to Run

### 1. Clone and create a virtual environment

The service was tested with Python 3.14.

```bash
git clone https://github.com/Ana02-12/flower-species-classifier.git
cd flower-species-classifier
python -m venv .venv
```

Activate it on Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux / macOS:

```bash
source .venv/bin/activate
```

### 2. Install dependencies and start the service

```bash
pip install -r requirements.txt
python -m uvicorn app.main:app
```

Open http://127.0.0.1:8000 (web page) or http://127.0.0.1:8000/docs (API).

### 3. Download the data (only needed for training)

1. Create a Kaggle account, open the [competition page](https://www.kaggle.com/competitions/tpu-getting-started) and accept the rules.
2. Create an API token in your Kaggle account settings and set it up as Kaggle describes.
3. Download and unzip the data:

```bash
pip install kaggle
kaggle competitions download -c tpu-getting-started
python -m zipfile -e tpu-getting-started.zip data
```

### 4. Train the model

Training was run on Kaggle with a GPU (Python 3.13). TensorFlow is used to read the TFRecords, so use Python 3.13 for the training environment.

```bash
pip install -r requirements.txt -r requirements-train.txt
python src/train.py --data-dir data/tfrecords-jpeg-224x224
```

## Roadmap
- [x] 01. Project setup
- [x] 02. Exploratory data analysis
- [x] 03. Data preparation and augmentation
- [x] 04. Custom CNN
- [x] 05. ResNet18 transfer learning and fine-tuning
- [x] 06. Model comparison
- [x] 07. Final pipeline: `train.py` and `predict.py`
- [x] 08. FastAPI service
- [x] 09. Docker
- [x] 10. Cloud deployment
- [x] 11. Documentation and submission

## Progress

### 01. Project setup

- Created the GitHub repo with the folder structure (`notebooks/`, `src/`, `app/`, `models/`) and `requirements.txt`.
- Linked the Kaggle notebook to GitHub.
- Checked the GPU environment (PyTorch 2.11, CUDA available) and fixed the random seed.

### 02. Exploratory data analysis

- The dataset has 12,753 train, 3,712 validation and 7,382 test images (224x224, TFRecord).
- The 104 classes are strongly imbalanced (18-782 images per class, median 88), with a similar distribution in train and validation.
- Because of the imbalance, I decided to track macro F1 and test class weights.
- Images vary in scale and background, so augmentation was planned.

### 03. Data preparation and augmentation

- TFRecords are read once with TensorFlow; JPEG bytes are kept in memory and decoded by a PyTorch `Dataset`.
- Added training augmentations (random resized crop, flip, rotation, color jitter) and ImageNet normalization.
- Created train and validation `DataLoader`s (batch size 64) and computed softened class weights.

### 04. Custom CNN

- Built a CNN with five convolutional blocks and trained it for 20 epochs with and without class weights (AdamW, cosine schedule, mixed precision).
- Best validation macro F1 is about 0.54 for both variants; accuracy is 0.63 without weights and 0.59 with weights.
- The F1 difference is within run-to-run noise. Best checkpoints are saved in `models/`.

### 05. ResNet18 transfer learning

- Trained a new 104-class head on a frozen ImageNet ResNet18 for 5 epochs (validation macro F1 0.679).
- Fine-tuned the whole network for 10 epochs with learning rate 1e-4: macro F1 0.888, accuracy 0.896.
- Class weights gave no improvement, so the unweighted fine-tuned model (`models/resnet18_finetuned.pth`) was selected.

### 06. Model comparison

- Compared Custom CNN and fine-tuned ResNet18 on the validation set.
- ResNet18: accuracy 0.896, macro F1 0.888. Custom CNN: accuracy 0.626, macro F1 0.538.
- Analyzed per-class F1, class frequency and the most frequent confusions.
- Selected ResNet18 for deployment.

### 07. train.py and predict.py

- `src/train.py` reproduces the two-stage ResNet18 training (head, then the whole network) and saves the best checkpoint by validation macro F1 to `outputs/`. It was smoke-tested in Kaggle on a small subset.
- `src/predict.py` loads `models/resnet18_finetuned.pth` and prints the top-5 classes for an image.
- `src/class_names.json` contains the 104 class names, visually checked on selected classes.

Install: `pip install -r requirements.txt` for prediction, `pip install -r requirements-train.txt` for training and notebooks.

```bash
python src/predict.py path/to/image.jpg
python src/train.py --data-dir path/to/tfrecords-jpeg-224x224
```

### 08. FastAPI service

- Added `app/main.py`: the model and class names are loaded once at startup.
- `GET /health` checks that the service is running.
- `POST /predict` accepts an image file and returns the top 5 classes with probabilities.
- Files that are not valid images are rejected with HTTP 400.
- Tested locally through the Swagger UI (`/docs`).

Run the service from the project root:

```powershell
pip install -r requirements.txt
python -m uvicorn app.main:app
```

Then open http://127.0.0.1:8000/docs.

### 09. Docker

- Added a `Dockerfile` based on `python:3.14-slim` with CPU-only PyTorch.
- Added `.dockerignore` so that only the service code, requirements and the selected model are copied.
- Built the image and checked `/health` and `/predict` inside the container.

Run the service with Docker:

```bash
docker build -t flower-classifier .
docker run --rm -p 8000:8000 flower-classifier
```

Then open http://127.0.0.1:8000/docs.

### 10. Cloud deployment

The service is deployed to a virtual private server (Ubuntu 24.04) as a Docker container. It listens on local port 8001, and nginx serves it at `flow.dazparts.com`. It was first deployed to a Yandex Cloud virtual machine.

- Web page: https://flow.dazparts.com
- API docs: https://flow.dazparts.com/docs
- `/health` and `/predict` were checked from an external computer

Deployment steps on the server:

```bash
git clone https://github.com/Ana02-12/flower-species-classifier.git
cd flower-species-classifier
sudo docker build -t flower-classifier .
sudo docker run -d --name flower --restart unless-stopped --memory 450m -p 127.0.0.1:8001:8000 flower-classifier
```

The nginx site for the domain forwards requests to `http://127.0.0.1:8001`.

![Prediction from the first cloud deployment](images/cloud_predict.png)

### 10.5. Web page

- Added a web page (`app/static/index.html`), served by FastAPI at `/`.
- Users can choose or drag in a photo and see the top 5 predictions with probability bars.
- The page works on top of the same `/predict` endpoint, so the model is unchanged.

![Web page on flow.dazparts.com](images/domain_page.png)

### 11. Documentation and submission

- Added setup, data download and training instructions to the README.
- Checked that a fresh clone of the repository builds and runs with Docker.