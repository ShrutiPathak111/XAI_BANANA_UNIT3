import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import shap
import urllib.request
from io import BytesIO
import cv2
import copy
import torch.nn.functional as F

# ─────────────────────────────────────────────
# Setup: Load pretrained ResNet18
# ─────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.eval()
model.to(device)

# ─────────────────────────────────────────────
# Load Banana Image
# ─────────────────────────────────────────────
urls = [
    "https://images.unsplash.com/photo-1571771894821-ce9b6c11b08e?w=400",
    "https://upload.wikimedia.org/wikipedia/commons/8/8a/Banana-Clip-Art.jpg",
]

img = None
for url in urls:
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=5) as response:
            img = Image.open(BytesIO(response.read())).convert("RGB")
        print(f"Image loaded from: {url}")
        break
    except Exception as e:
        print(f"Failed: {url} → {e}")

if img is None:
    try:
        img = Image.open("banana.jpg").convert("RGB")
        print("Loaded local banana.jpg")
    except:
        print("Using synthetic banana.")
        img_array = np.ones((224, 224, 3), dtype=np.uint8) * 255
        for y in range(224):
            for x in range(224):
                if ((x - 112) / 80) ** 2 + ((y - 112) / 40) ** 2 < 1:
                    img_array[y, x] = [255, 225, 0]
        img = Image.fromarray(img_array)

# ─────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

input_tensor = preprocess(img).unsqueeze(0).to(device)

# ─────────────────────────────────────────────
# TASK 3: Network Dissection on Banana Feature Maps
# ─────────────────────────────────────────────
feature_maps = {}

def hook_fn(module, input, output):
    feature_maps['layer4'] = output.detach()

hook = model.layer4.register_forward_hook(hook_fn)

with torch.no_grad():
    output = model(input_tensor)

hook.remove()

fmaps = feature_maps['layer4'].squeeze(0)
avg_activations = fmaps.mean(dim=(1, 2))
max_channel = avg_activations.argmax().item()
print(f"\nTask 3:")
print(f"  Channel with max average activation: {max_channel}")
print(f"  Average activation value: {avg_activations[max_channel]:.4f}")

best_fmap = fmaps[max_channel].cpu().numpy()

# ── Plot 1: Original + Feature Map + Overlay ──
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Task 3: Network Dissection on Banana Feature Maps", fontsize=14, fontweight='bold')

axes[0].imshow(img.resize((224, 224)))
axes[0].set_title("Original Banana Image")
axes[0].axis('off')

im1 = axes[1].imshow(best_fmap, cmap='jet')
axes[1].set_title(f"Feature Map - Channel {max_channel}\n(Max Avg Activation)")
axes[1].axis('off')
plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

img_np = np.array(img.resize((224, 224)))
heatmap = cv2.resize(best_fmap, (224, 224))
heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
heatmap_colored = cm.jet(heatmap)[:, :, :3]
overlay = (0.5 * img_np / 255.0 + 0.5 * heatmap_colored)
overlay = np.clip(overlay, 0, 1)

axes[2].imshow(overlay)
axes[2].set_title(f"Overlay: Channel {max_channel} on Image")
axes[2].axis('off')

plt.tight_layout()
plt.savefig("task3_feature_map.png", dpi=150, bbox_inches='tight')
plt.show()
print("  Saved: task3_feature_map.png")

# ── Plot 2: Top 9 Channels Grid ──
fig2, ax_grid = plt.subplots(3, 3, figsize=(10, 10))
fig2.suptitle("Task 3: Top 9 Channels by Average Activation", fontsize=13, fontweight='bold')
top9 = avg_activations.topk(9).indices.cpu().numpy()
for idx, ch in enumerate(top9):
    r, c = divmod(idx, 3)
    ax_grid[r][c].imshow(fmaps[ch].cpu().numpy(), cmap='hot')
    ax_grid[r][c].set_title(f"Ch {ch} | avg={avg_activations[ch]:.2f}", fontsize=9)
    ax_grid[r][c].axis('off')
plt.tight_layout()
plt.savefig("task3_top9_channels.png", dpi=150, bbox_inches='tight')
plt.show()
print("  Saved: task3_top9_channels.png")

# ─────────────────────────────────────────────
# TASK 4: SHAP Explanation for Banana Image
# ─────────────────────────────────────────────
BANANA_CLASS = 954

# ── Fully safe ResNet18 with NO inplace ops anywhere ──
class SafeBasicBlock(nn.Module):
    expansion = 1
    def __init__(self, block):
        super().__init__()
        self.conv1      = block.conv1
        self.bn1        = block.bn1
        self.conv2      = block.conv2
        self.bn2        = block.bn2
        self.downsample = block.downsample
        self.stride     = block.stride

    def forward(self, x):
        identity = x.clone()
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out, inplace=False)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out = out + identity
        out = F.relu(out, inplace=False)
        return out

class SafeResNet18(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.conv1   = original.conv1
        self.bn1     = original.bn1
        self.maxpool = original.maxpool
        self.layer1  = nn.Sequential(*[SafeBasicBlock(b) for b in original.layer1])
        self.layer2  = nn.Sequential(*[SafeBasicBlock(b) for b in original.layer2])
        self.layer3  = nn.Sequential(*[SafeBasicBlock(b) for b in original.layer3])
        self.layer4  = nn.Sequential(*[SafeBasicBlock(b) for b in original.layer4])
        self.avgpool = original.avgpool
        self.fc      = original.fc

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x, inplace=False)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

class BananaWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)[:, BANANA_CLASS].unsqueeze(1)

shap_model = SafeResNet18(model).to(device)
shap_model.eval()

wrapped_model = BananaWrapper(shap_model).to(device)
wrapped_model.eval()

# Background: 10 black images as baseline
background = torch.zeros(10, 3, 224, 224).to(device)

print("\nTask 4:")
print("  Running SHAP DeepExplainer...")
explainer = shap.DeepExplainer(wrapped_model, background)
shap_values = explainer.shap_values(input_tensor, check_additivity=False)

if isinstance(shap_values, list):
    sv = shap_values[0]
else:
    sv = shap_values

sv = sv.squeeze(0)           # (3, 224, 224)
shap_sum = sv.sum(axis=0)    # (224, 224)
shap_sum = np.squeeze(shap_sum)  # ensure exactly (224, 224)

print(f"  SHAP values shape: {shap_sum.shape}")

# ── Plot 3: SHAP Explanation ──
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Task 4: SHAP DeepExplainer — Banana Image", fontsize=14, fontweight='bold')

axes[0].imshow(img.resize((224, 224)))
axes[0].set_title("Original Banana Image")
axes[0].axis('off')

vmax = np.abs(shap_sum).max()
im2 = axes[1].imshow(shap_sum, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
axes[1].set_title("SHAP Values\n(Red=Positive, Blue=Negative)")
axes[1].axis('off')
plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)

# Overlay: ensure shap_sum is 2D before colormap
img_norm   = np.array(img.resize((224, 224))) / 255.0          # (224,224,3)
shap_2d    = shap_sum.squeeze() if shap_sum.ndim > 2 else shap_sum
shap_norm  = (shap_2d - shap_2d.min()) / (shap_2d.max() - shap_2d.min() + 1e-8)
shap_rgb   = np.array(cm.RdBu_r(shap_norm))[:, :, :3]         # (224,224,3)
overlay_shap = 0.5 * img_norm + 0.5 * shap_rgb
overlay_shap = np.clip(overlay_shap, 0, 1)

axes[2].imshow(overlay_shap)
axes[2].set_title("SHAP Overlay on Image")
axes[2].axis('off')

plt.tight_layout()
plt.savefig("task4_shap_explanation.png", dpi=150, bbox_inches='tight')
plt.show()
print("  Saved: task4_shap_explanation.png")

# ── Plot 4: Positive vs Negative Contributions ──
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Task 4: Positive vs Negative SHAP Contributions", fontsize=13, fontweight='bold')

pos_shap = np.clip(shap_sum, 0, None)
neg_shap = np.clip(shap_sum, None, 0)

axes[0].imshow(img.resize((224, 224)))
axes[0].imshow(pos_shap, cmap='Reds', alpha=0.6,
               vmin=0, vmax=pos_shap.max() if pos_shap.max() > 0 else 1)
axes[0].set_title("Positive Contributions (Red)\n→ Pushes toward 'Banana'")
axes[0].axis('off')

axes[1].imshow(img.resize((224, 224)))
axes[1].imshow(-neg_shap, cmap='Blues', alpha=0.6,
               vmin=0, vmax=(-neg_shap).max() if (-neg_shap).max() > 0 else 1)
axes[1].set_title("Negative Contributions (Blue)\n→ Pushes away from 'Banana'")
axes[1].axis('off')

plt.tight_layout()
plt.savefig("task4_pos_neg_shap.png", dpi=150, bbox_inches='tight')
plt.show()
print("  Saved: task4_pos_neg_shap.png")

# ─────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────
print("\n===== SUMMARY =====")
print(f"Task 3:")
print(f"  Layer4 feature map shape: {fmaps.shape}")
print(f"  Max activation channel: {max_channel}")
print(f"  Activation value: {avg_activations[max_channel]:.4f}")
print(f"Task 4:")
print(f"  Banana class logit: {output[0, BANANA_CLASS]:.4f}")
print(f"  Top predicted class: {output.argmax().item()}")
print(f"  Max positive SHAP: {pos_shap.max():.6f}")
print(f"  Max negative SHAP: {neg_shap.min():.6f}")
