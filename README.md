# Image Classification API

Image classification using ResNet18, PyTorch, CIFAR-10,
FastAPI and Docker.

## API Endpoints
- GET /
- GET /health
- POST /predict

## Run locally

pip install -r requirements.txt

uvicorn app:app --reload

Open http://127.0.0.1:8000/docs

## Docker

docker build -t image-classifier-api .

docker run -p 8000:8000 image-classifier-api

## Model
ResNet18 trained on a 2,000-image CIFAR-10 subset.
