from fastapi import FastAPI, File, UploadFile, HTTPException
import os, shutil
from urllib.parse import quote, urlparse
from ml.inference import predict_with_lrp, validate_input_image
from config import MEDIA_ROOT, MEDIA_URL 
from starlette.staticfiles import StaticFiles 


app = FastAPI()
media_mount_path = urlparse(MEDIA_URL).path.strip("/")
if not media_mount_path.startswith("/"):
    media_mount_path = "/" + media_mount_path

app.mount(media_mount_path, StaticFiles(directory=MEDIA_ROOT), name="media")


@app.get("/")
async def home():
    """Home endpoint"""
    return {
        "success": True,
        "message": "You are at the home page, use /classify/ endpoint for image classification",
        "data": None
    }


@app.post("/classify/")
async def classify(image: UploadFile = File(...)):
    """
    Validates and classifies the uploaded image using ML models.
    Returns a standardized response schema with success, message, and data fields.
    """
    # create uploads dir
    uploads_dir = os.path.join(MEDIA_ROOT, "uploads")
    os.makedirs(uploads_dir, exist_ok=True)

    # save uploaded file
    safe_name = os.path.basename(image.filename)
    file_path = os.path.join(uploads_dir, safe_name)
    with open(file_path, "wb") as f:
        shutil.copyfileobj(image.file, f)

    # --- NEW: Validation Step ---
    is_maize, val_confidence = validate_input_image(file_path)
    
    if not is_maize:
        # Return error response with validation failure
        error_msg = f"Oops! The uploaded image was identified as a non-maize leaf with a confidence score of {val_confidence}%."
        return {
            "success": False,
            "message": error_msg,
            "data": None
        }

    # --- EXISTING: Main Classification Step ---
    lime_explanations_dir = os.path.join(MEDIA_ROOT, "lime_explanations")
    os.makedirs(lime_explanations_dir, exist_ok=True) 
    
    result = predict_with_lrp(file_path, save_dir=lime_explanations_dir)
    
    # Get the class name from the ML model result
    model_class = result.get("class", "")

    lime_path = result.get("lime_path")
    lime_url = None
    if lime_path:
        # Encode the filename to ensure spaces become %20 and other chars are safe
        encoded_lime_filename = quote(os.path.basename(lime_path))
        lime_url = f"{MEDIA_URL}lime_explanations/{encoded_lime_filename}"

    # Encode the filename to ensure spaces become %20 and other chars are safe
    encoded_safe_name = quote(safe_name)
    saved_image_url = f"{MEDIA_URL}uploads/{encoded_safe_name}"

    return {
        "success": True,
        "message": "Classification completed successfully",
        "data": {
            "result": model_class,
            "confidence": result.get("confidence"),
            "lime_image": lime_url,
            "saved_image": saved_image_url,
            "recommendations": None
        }
    }
