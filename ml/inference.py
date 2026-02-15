# core/ml/inference.py
import os
import numpy as np
import torch
from PIL import Image
import torch.nn.functional as F
import cv2 
from .model_loader import model, device, class_names
from .transforms import transform_test 

# --- LRP Utility Functions ---

def normalize_map_torch(x):
    x = x - x.min()
    maxv = x.max()
    if maxv > 0:
        x = x / maxv
    return x

def apply_colormap_on_image(org_img, activation, alpha=0.45):
    act_uint8 = (activation * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(act_uint8, cv2.COLORMAP_JET)[:, :, ::-1] / 255.0
    overlay = (1 - alpha) * org_img + alpha * heatmap
    return np.clip(overlay, 0, 1)

def optimized_transformer_lrp(model, input_tensor):
    """
    Fast pure-PyTorch implementation of relevance.
    """
    model.eval()
    
    # -----------------------------
    # Forward pass
    # -----------------------------
    logits = model(input_tensor)      # (1, num_classes)
    cls_idx = int(logits.argmax(dim=1))

    # -----------------------------
    # Relevance seed at classifier output
    # -----------------------------
    relevance = torch.zeros_like(logits)
    relevance[0, cls_idx] = logits[0, cls_idx]

    # -----------------------------
    # Single backward pass
    # -----------------------------
    model.zero_grad()
    logits.backward(gradient=relevance, retain_graph=False)

    # -----------------------------
    # Extract patch embeddings
    # -----------------------------
    with torch.no_grad():
        x = model.patch_embed(input_tensor)

        if x.ndim == 4: # Handle case where patch_embed outputs a feature map
            B, C, H, W = x.shape
            patches = x.view(B, C, H*W).transpose(1, 2)  # (1, N, D)
        else:
            patches = x  # already (1, N, D)

    # -----------------------------
    # FAST PATCH RELEVANCE
    # -----------------------------
    # FIX: Do not slice [0, 1:]. patch_embed output does NOT have CLS token.
    # We use all patches.
    R_patch = torch.norm(patches[0], dim=1)  # Shape: (196,)
    R_patch = normalize_map_torch(R_patch)   

    # -----------------------------
    # Reshape and upsample to 224x224
    # -----------------------------
    # 196 patches -> sqrt(196) = 14. 
    num_patch_side = int(R_patch.shape[0] ** 0.5) 
    
    # This will now be .view(14, 14) which equals 196. Perfect fit.
    R_grid = R_patch.view(num_patch_side, num_patch_side)  

    R_img = F.interpolate(
        R_grid.unsqueeze(0).unsqueeze(0),
        size=(224, 224),
        mode='bilinear',
        align_corners=False
    ).squeeze().cpu()

    R_img = normalize_map_torch(R_img).cpu().numpy().astype(np.float32)
    return R_img, logits


# --- Main Prediction Function (LRP) ---

def predict_with_lrp(image_path, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    
    # Load and prepare image 
    img = Image.open(image_path).convert("RGB")
    img_224 = img.resize((224, 224))
    rgb_np = np.array(img_224).astype(np.float32) / 255.0 
    
    tensor_img = transform_test(img).unsqueeze(0).to(device)

    # Run LRP
    R_img, logits = optimized_transformer_lrp(model, tensor_img)

    # Prediction
    probs = torch.softmax(logits, dim=1)[0]
    pred_idx = int(torch.argmax(probs))
    pred_class = class_names[pred_idx]
    conf = float(probs[pred_idx]) * 100

    # Overlay
    overlay = apply_colormap_on_image(rgb_np, R_img, alpha=0.5)

    save_path = os.path.join(save_dir, f"LRP_{os.path.basename(image_path)}")
    # Ensure saved as standard format (png/jpg) even if input was webp
    if save_path.endswith(".webp"):
        save_path = save_path.replace(".webp", ".jpg")
        
    cv2.imwrite(save_path, (overlay * 255).astype(np.uint8)[:, :, ::-1])
    
    return {"class": pred_class, "confidence": round(conf, 2), "lime_path": save_path}