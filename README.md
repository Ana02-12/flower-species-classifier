# 🌸 Flower Species Classifier

ML Zoomcamp 2026 — Capstone Project 1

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

## Roadmap
- [ ] 01. Project setup
- [ ] 02. Exploratory data analysis
- [ ] 03. Data preparation and augmentation
- [ ] 04. Custom CNN
- [ ] 05. ResNet18 transfer learning and fine-tuning
- [ ] 06. Model comparison
- [ ] 07. Final pipeline: `train.py` and `predict.py`
- [ ] 08. FastAPI service
- [ ] 09. Docker
- [ ] 10. Cloud deployment
- [ ] 11. Documentation and submission