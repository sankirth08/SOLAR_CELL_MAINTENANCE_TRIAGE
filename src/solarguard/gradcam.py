import torch
import torch.nn.functional as F
import numpy as np

class GradCAM:
    """Grad-CAM for torchvision EfficientNet-B0 feature extractor."""

    def __init__(self, model):
        self.model = model
        self.activations = None
        self.gradients = None
        self.handle_f = model.features[-1].register_forward_hook(self._save_activation)
        self.handle_b = model.features[-1].register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output):
        self.activations = output

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def __call__(self, x):
        if x.shape[0] != 1:
            raise ValueError("Grad-CAM expects exactly one image at a time.")
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            score = self.model(x).reshape(-1)[0]
            score.backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations and gradients.")
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

    def close(self):
        self.handle_f.remove()
        self.handle_b.remove()
