import io
import torch
import torch.nn as nn

from PIL import Image
from torchvision import models, transforms
from fastapi import FastAPI, UploadFile, File, HTTPException

app = FastAPI(title="Image Classification API")

device = torch.device("cpu")

checkpoint = torch.load(
    "best_model.pth",
    map_location=device,
    weights_only=True
)

classes = checkpoint["classes"]

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

@app.get("/")
def home():
    return {"message": "Image Classification API is running"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        content = await file.read()

        if not content:
            raise HTTPException(400, "Empty image file")

        image = Image.open(io.BytesIO(content)).convert("RGB")
        tensor = transform(image).unsqueeze(0)

        with torch.no_grad():
            outputs = model(tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, prediction = probabilities.max(dim=1)

        return {
            "predicted_class": classes[prediction.item()],
            "confidence": round(confidence.item() * 100, 2)
        }

    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, "Invalid image or prediction error")
