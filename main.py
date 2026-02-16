from fastapi import FastAPI, File, UploadFile, HTTPException
import os, shutil
from urllib.parse import quote, urlparse
from ml.inference import predict_with_lrp 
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
    return {"message": "you are at the home page, use classify/ for classification"}


@app.post("/classify/")
async def classify(image: UploadFile = File(...)):
    """
    Classifies the uploaded image using the ML model and returns the result,
    confidence, and URLs for the images. Recommendations are now handled 
    by the client/frontend.
    """
    # create uploads dir
    uploads_dir = os.path.join(MEDIA_ROOT, "uploads")
    os.makedirs(uploads_dir, exist_ok=True)

    # save uploaded file
    safe_name = os.path.basename(image.filename)
    file_path = os.path.join(uploads_dir, safe_name)
    with open(file_path, "wb") as f:
        shutil.copyfileobj(image.file, f)

    # run inference (synchronous; if heavy consider async process queue)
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

    # recommendation variable is now always initialized to None
    recommendation = None
    # Encode the filename to ensure spaces become %20 and other chars are safe
    encoded_safe_name = quote(safe_name)
    saved_image_url = f"{MEDIA_URL}uploads/{encoded_safe_name}"

    return {
        "result": model_class,
        "confidence": result.get("confidence"),
        "lime_image": lime_url,
        "saved_image": saved_image_url,
        "recommendations": recommendation, # Now always None
    }
