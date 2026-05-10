# core/ml/inference.py
import os
import types
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import cv2

from .model_loader import model, device, class_names, validator_model, validator_class_names
from .transforms import transform_test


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


def enable_chefer_attribution(model_instance):
    # Patch attention forward once so maps + gradients are available after backward.
    if getattr(model_instance, "_chefer_patched", False):
        return

    for blk in model_instance.blocks:
        attn_module = blk.attn

        def forward_with_hooks(self, x):
            B, N, C = x.shape

            qkv = self.qkv(x)
            qkv = qkv.reshape(B, N, 3, self.num_heads, C // self.num_heads)
            qkv = qkv.permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]

            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)

            self.attn_map = attn
            attn.register_hook(lambda grad: setattr(self, "attn_grad", grad))

            attn = self.attn_drop(attn)
            x = (attn @ v).transpose(1, 2).reshape(B, N, C)
            x = self.proj(x)
            x = self.proj_drop(x)
            return x

        attn_module.forward = types.MethodType(forward_with_hooks, attn_module)

    setattr(model_instance, "_chefer_patched", True)


def validate_input_image(image_path):
    """
    Validates if the uploaded image is a maize leaf.
    Returns (is_valid: bool, confidence: int)
    """
    img = Image.open(image_path).convert("RGB")
    tensor_img = transform_test(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = validator_model(tensor_img)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, dim=1)
    
    predicted_class = validator_class_names[predicted_idx.item()]
    conf_score = int(round(confidence.item() * 100))  # Round to whole number
    
    is_maize = (predicted_class == 'maize')
    return is_maize, conf_score


def chefer_attribution(model_instance, input_tensor, target_class=None):
    model_instance.zero_grad()
    logits = model_instance(input_tensor)

    if target_class is None:
        target_class = logits.argmax(dim=-1)

    if isinstance(target_class, torch.Tensor):
        target_idx = int(target_class.item())
    else:
        target_idx = int(target_class)

    loss = logits[0, target_idx]
    loss.backward()

    attn_maps = [blk.attn.attn_map for blk in model_instance.blocks]
    attn_grads = [blk.attn.attn_grad for blk in model_instance.blocks]

    attn_maps = [a[0] for a in attn_maps]
    attn_grads = [g[0] for g in attn_grads]

    num_tokens = attn_maps[0].size(-1)
    relevance = torch.eye(num_tokens, device=input_tensor.device)

    for attn, grad in zip(reversed(attn_maps), reversed(attn_grads)):
        attn = attn.mean(dim=0)
        grad = grad.mean(dim=0)

        cam = (attn * grad).clamp(min=0)
        cam = cam + torch.eye(num_tokens, device=cam.device)
        cam = cam / cam.sum(dim=-1, keepdim=True)

        relevance = cam @ relevance

    patch_rel = relevance[0, 1:]
    patch_rel = normalize_map_torch(patch_rel)

    grid_size = int(patch_rel.shape[0] ** 0.5)
    heatmap = patch_rel.view(grid_size, grid_size)
    heatmap = F.interpolate(
        heatmap.unsqueeze(0).unsqueeze(0),
        size=(224, 224),
        mode="bilinear",
        align_corners=False,
    ).squeeze()

    heatmap = normalize_map_torch(heatmap).detach().cpu().numpy().astype(np.float32)
    return heatmap, logits


def predict_with_lrp(image_path, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    img = Image.open(image_path).convert("RGB")
    img_224 = img.resize((224, 224))
    rgb_np = np.array(img_224).astype(np.float32) / 255.0

    tensor_img = transform_test(img)
    if not isinstance(tensor_img, torch.Tensor):
        raise TypeError("Expected transform_test to return a torch.Tensor")
    tensor_img = tensor_img.unsqueeze(0).to(device)

    model.eval()
    enable_chefer_attribution(model)
    heatmap, logits = chefer_attribution(model, tensor_img)

    probs = torch.softmax(logits, dim=1)[0]
    pred_idx = int(torch.argmax(probs))
    pred_class = class_names[pred_idx]
    conf = int(round(float(probs[pred_idx]) * 100))  # Round to whole number

    overlay = apply_colormap_on_image(rgb_np, heatmap, alpha=0.5)

    # Keep legacy naming + response key compatibility for frontend integration.
    save_path = os.path.join(save_dir, f"LRP_{os.path.basename(image_path)}")
    if save_path.endswith(".webp"):
        save_path = save_path.replace(".webp", ".jpg")

    cv2.imwrite(save_path, (overlay * 255).astype(np.uint8)[:, :, ::-1])

    return {"class": pred_class, "confidence": conf, "lime_path": save_path}