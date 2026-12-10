"""Frozen image encoders that map RGB images to L2-normalised embeddings.

    enc = load_encoder("dinov2_vits14")          # downloaded once via torch.hub
    z = enc(images)                              # list of (H, W, 3) uint8 RGB arrays or PIL images -> (n, d) tensor

dinov2_vits14 / dinov2_vitb14   DINOv2 (Oquab et al., 2023), CLS token, 224 x 224 input
clip_vitb16                     CLIP ViT-B/16 image tower (Radford et al., 2021), via transformers
"""
import numpy as np

ENCODERS = ["dinov2_vits14", "dinov2_vitb14", "clip_vitb16"]


class Encoder:
    def __init__(self, name, device=None, batch_size=128):
        import torch
        self.name, self.batch = name, batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if name.startswith("dinov2"):
            self.net = torch.hub.load("facebookresearch/dinov2", name, verbose=False)
            self.mean, self.std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
            self._fwd = lambda x: self.net(x)
        elif name == "clip_vitb16":
            from transformers import CLIPVisionModelWithProjection
            self.net = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-base-patch16")
            self.mean, self.std = (0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758)
            self._fwd = lambda x: self.net(pixel_values=x).image_embeds
        else:
            raise ValueError(f"unknown encoder {name}; choose from {ENCODERS}")
        self.net = self.net.to(self.device).eval()

    def preprocess(self, images):
        import cv2
        import torch
        out = []
        for im in images:
            a = np.asarray(im.convert("RGB") if hasattr(im, "convert") else im)
            a = cv2.resize(a, (224, 224), interpolation=cv2.INTER_CUBIC if min(a.shape[:2]) < 224 else cv2.INTER_AREA)
            out.append((a.astype(np.float32) / 255 - self.mean) / self.std)
        return torch.from_numpy(np.stack(out).transpose(0, 3, 1, 2).astype(np.float32))

    def __call__(self, images):
        import torch
        zs = []
        with torch.no_grad():
            for i in range(0, len(images), self.batch):
                x = self.preprocess(images[i:i + self.batch]).to(self.device)
                with torch.autocast(self.device if self.device != "cpu" else "cpu", enabled=self.device != "cpu"):
                    z = self._fwd(x).float()
                zs.append(torch.nn.functional.normalize(z, dim=1).cpu())
        return torch.cat(zs)


def load_encoder(name="dinov2_vits14", device=None):
    return Encoder(name, device)
