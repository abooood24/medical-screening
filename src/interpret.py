"""Where is the model looking? Grad-CAM and occlusion sensitivity maps."""
import numpy as np
import torch
import torch.nn.functional as F
import cv2


class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(lambda m, i, o: setattr(self, "acts", o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grads", go[0]))

    def __call__(self, x, cls=None):
        self.model.eval()
        x = x.clone().requires_grad_(True)  # lets gradients flow even through a frozen backbone
        out = self.model(x)
        cls = int(out.argmax(1)) if cls is None else cls
        self.model.zero_grad()
        out[0, cls].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1))[0]
        cam = cam / (cam.max() + 1e-8)
        return cv2.resize(cam.detach().cpu().numpy(), (x.shape[3], x.shape[2])), cls


@torch.no_grad()
def occlusion_map(model, x, cls, patch=32, stride=16, fill=0.0):
    """Drop in class probability when a grey patch hides each region (course Week 12)."""
    model.eval()
    base = torch.softmax(model(x), 1)[0, cls].item()
    _, _, H, W = x.shape
    heat = np.zeros(((H - patch) // stride + 1, (W - patch) // stride + 1), np.float32)
    for i, y in enumerate(range(0, H - patch + 1, stride)):
        batch = []
        for xx in range(0, W - patch + 1, stride):
            xo = x.clone()
            xo[:, :, y:y + patch, xx:xx + patch] = fill
            batch.append(xo)
        p = torch.softmax(model(torch.cat(batch)), 1)[:, cls].cpu().numpy()
        heat[i] = base - p
    heat = np.clip(heat, 0, None)
    return cv2.resize(heat / (heat.max() + 1e-8), (W, H))


def overlay(rgb_uint8, heat, alpha=0.45):
    cmap = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    return (alpha * cmap + (1 - alpha) * rgb_uint8).astype(np.uint8)


def denormalise(t):
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = t.permute(1, 2, 0).cpu().numpy() * std + mean
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)
