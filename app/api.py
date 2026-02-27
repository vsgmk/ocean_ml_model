from fastapi import FastAPI, UploadFile, File, Header, HTTPException, Depends
from src.inference.pipeline import InferencePipeline
import tempfile
import shutil
import os
import torch

app = FastAPI(title="Ocean AI Verification & Hazard Detection API")

# ==============================
# Load API Key from Environment
# ==============================
API_KEY = "ocean_ai_super_secret_key_2026"
# API_KEY = os.getenv("API_KEY")

if not API_KEY:
    raise RuntimeError("API_KEY not set in environment variables")


# ==============================
# Load Models Once at Startup
# ==============================
pipeline = InferencePipeline(
    ai_model_path="models/ai_detector/v1/model.pth",
    hazard_model_path="models/hazard_classifier/v1/model.pth",
    ai_config_path="configs/ai_detector_config.yaml",
    hazard_config_path="configs/hazard_model_config.yaml",
    ai_class_mapping_path="models/ai_detector/v1/class_mapping.json",
    hazard_class_mapping_path="models/hazard_classifier/v1/class_mapping.json"
)


# ==============================
# API Key Verification Function
# ==============================
def verify_api_key(x_api_key: str = Header(...)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API Key")


# ==============================
# Prediction Endpoint
# ==============================
@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    _: str = Depends(verify_api_key)
):
    try:
        # Save uploaded image temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            shutil.copyfileobj(file.file, tmp)
            temp_path = tmp.name

        # Disable gradient calculation (important for CPU optimization)
        with torch.no_grad():
            result = pipeline.predict_image(temp_path)

        os.remove(temp_path)

        return {
            "authenticity": result["authenticity"],
            "auth_confidence": round(float(result["auth_confidence"]), 2),
            "hazard": result["hazard"],
            "hazard_confidence": round(float(result["hazard_confidence"]), 2)
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))