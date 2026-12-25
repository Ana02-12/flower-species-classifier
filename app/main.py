import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from src.predict import CLASSES_PATH, load_model, predict

resources = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once at startup: load the model and class names
    resources["model"] = load_model()
    with open(CLASSES_PATH, encoding="utf-8") as f:
        resources["class_names"] = json.load(f)
    yield
    resources.clear()


app = FastAPI(title="Flower Species Classifier", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict_flower(file: UploadFile = File(...)):
    try:
        image = Image.open(file.file)
        image.load()  # read the whole file to catch broken images
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="The file is not a valid image.")

    predictions = predict(
        resources["model"], image, resources["class_names"], top_k=5
    )
    return {"filename": file.filename, "predictions": predictions}