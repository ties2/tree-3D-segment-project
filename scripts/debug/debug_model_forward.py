# debug_model_forward.py
import torch
import sys, os
sys.path.insert(0, "../..")  # Project root

# Import the model (adjust the path)
from PTV3.train_litept import LitePTWrapper, PearTreeDataset
import glob

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = LitePTWrapper(in_channels=14, num_classes=4).to(device)
model.eval()

# Create a synthetic batch
B, N = 1, 8192
batch = {
    "coord": torch.randn(B, N, 3).to(device),
    "feat":  torch.randn(B, N, 14).to(device),
    "label": torch.zeros(B, N, dtype=torch.long).to(device),
}

print("=== INPUT SHAPES ===")
for k, v in batch.items():
    print(f"  {k:8s}: {tuple(v.shape)}  dtype={v.dtype}")

# ── Hook to observe the shape of each layer ──
hooks = []
def make_hook(name):
    def hook(module, inp, out):
        if hasattr(out, 'feat'):
            print(f"  [{name}]  feat: {tuple(out.feat.shape)}")
        elif isinstance(out, torch.Tensor):
            print(f"  [{name}]  out: {tuple(out.shape)}")
    return hook

model.backbone.embedding.register_forward_hook(make_hook("Embedding/Stem"))
model.backbone.enc.enc0.register_forward_hook(make_hook("Encoder E0"))
model.backbone.enc.enc1.register_forward_hook(make_hook("Encoder E1"))
model.backbone.enc.enc2.register_forward_hook(make_hook("Encoder E2"))
model.backbone.enc.enc3.register_forward_hook(make_hook("Encoder E3"))
model.backbone.enc.enc4.register_forward_hook(make_hook("Encoder E4"))
model.backbone.dec.dec3.register_forward_hook(make_hook("Decoder D3"))
model.backbone.dec.dec2.register_forward_hook(make_hook("Decoder D2"))
model.backbone.dec.dec1.register_forward_hook(make_hook("Decoder D1"))
model.backbone.dec.dec0.register_forward_hook(make_hook("Decoder D0"))

print("\n=== LAYER-BY-LAYER SHAPES ===")
with torch.no_grad():
    out = model(batch)

print(f"\n=== FINAL OUTPUT ===")
print(f"  logits shape: {tuple(out.shape)}")   # (B, N, 4)
print(f"  pred shape:   {tuple(out.argmax(-1).shape)}")  # (B, N)

preds = out.argmax(-1)[0].cpu().numpy()
import numpy as np
unique, counts = np.unique(preds, return_counts=True)
print(f"\n  Model prediction on synthetic batch:")
for u, c in zip(unique, counts):
    print(f"    class {u}: {c:,} pts")


