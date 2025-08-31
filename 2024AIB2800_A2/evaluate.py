# python evaluate.py <model_ckpt path> <test-imgs dir>
# python evaluate.py  "/home/scai/mtech/aib242800/scratch/AIL721/A2/"  "/home/scai/mtech/aib242800/scratch/AIL721/A2/Butterfly/valid/ADONIS"

import sys
import os
import pandas as pd
import torch
import torch.nn as nn
from torchvision import transforms
import torch.utils.data as data
from PIL import Image

import time
import numpy as np
import cv2
import torch.nn.functional as F
from torch.utils.data import DataLoader

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class Residual_Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=False):
        super(Residual_Block, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.batchNorm1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.batchNorm2 = nn.BatchNorm2d(out_channels)
        
        self.downsample = downsample
        if downsample:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x
        if self.downsample:
            identity = self.shortcut(x)
        
        out = self.conv1(x)
        out = self.batchNorm1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.batchNorm2(out)
        
        out += identity
        out = self.relu(out)
        
        return out

class ResNet(nn.Module):
    def __init__(self, n, num_classes):
        super(ResNet, self).__init__()
        self.in_channels = 32

        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.batchNorm1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = self._make_layer(32, n, stride=1)
        self.layer2 = self._make_layer(64, n, stride=2)
        self.layer3 = self._make_layer(128, n, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, num_classes)

    def _make_layer(self, out_channels, blocks, stride):
        layers = []
        layers.append(Residual_Block(self.in_channels, out_channels, stride, downsample=True))
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(Residual_Block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.batchNorm1(x)
        x = self.relu(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

class GradCamExtractor:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.feature_maps = None

        self.target_layer.register_forward_hook(self.save_feature_maps)
        self.target_layer.register_full_backward_hook(self.save_gradients)

    def save_feature_maps(self, module, input, output):
        self.feature_maps = output

    def save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def compute_grad_cam(self, image, target_class):
        image.requires_grad_()
        output = self.model(image)
        pred_class_score = output[:, target_class]
        self.model.zero_grad()
        pred_class_score.backward()

        weights = self.gradients.mean(dim=(2, 3))
        grad_cam_map = (weights[:, :, None, None] * self.feature_maps).sum(dim=1)
        grad_cam_map = F.relu(grad_cam_map)

        return grad_cam_map.detach().cpu().numpy()

def postprocess_mask(importance_map):
    importance_map = np.array(importance_map, dtype=np.float32)
    importance_map -= np.min(importance_map)
    if np.max(importance_map) > 0:
        importance_map /= np.max(importance_map)
    heatmap = (importance_map * 255).astype(np.uint8)

    if len(heatmap.shape) == 3 and heatmap.shape[-1] == 3:
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2GRAY)

    heatmap = np.squeeze(heatmap).astype(np.uint8)

    _, binary_mask = cv2.threshold(heatmap, 11, 255, cv2.THRESH_BINARY)

    # Morphological operations
    kernel = np.ones((7, 7), np.uint8)
    cleaned_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
    cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_OPEN, kernel)
    cleaned_mask = np.squeeze(cleaned_mask).astype(np.uint8)

    # Contours
    contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    final_mask = np.zeros_like(cleaned_mask)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(final_mask, [largest_contour], -1, 255, thickness=cv2.FILLED)

    return final_mask

def predict(model, test_img_dir):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    image_names = []
    labels = []
    os.makedirs("seg_maps", exist_ok=True)

    class_labels = {0: 'ADONIS', 1: 'AFRICAN GIANT SWALLOWTAIL', 2: 'AMERICAN SNOOT', 3: 'AN 88', 4: 'APPOLLO', 5: 'ARCIGERA FLOWER MOTH', 6: 'ATALA', 7: 'ATLAS MOTH', 8: 'BANDED ORANGE HELICONIAN', 9: 'BANDED PEACOCK', 10: 'BANDED TIGER MOTH', 11: 'BECKERS WHITE', 12: 'BIRD CHERRY ERMINE MOTH', 13: 'BLACK HAIRSTREAK', 14: 'BLUE MORPHO', 15: 'BLUE SPOTTED CROW', 16: 'BROOKES BIRDWING', 17: 'BROWN ARGUS', 18: 'BROWN SIPROETA', 19: 'CABBAGE WHITE', 20: 'CAIRNS BIRDWING', 21: 'CHALK HILL BLUE', 22: 'CHECQUERED SKIPPER', 23: 'CHESTNUT', 24: 'CINNABAR MOTH', 25: 'CLEARWING MOTH', 26: 'CLEOPATRA', 27: 'CLODIUS PARNASSIAN', 28: 'CLOUDED SULPHUR', 29: 'COMET MOTH', 30: 'COMMON BANDED AWL', 31: 'COMMON WOOD-NYMPH', 32: 'COPPER TAIL', 33: 'CRECENT', 34: 'CRIMSON PATCH', 35: 'DANAID EGGFLY', 36: 'EASTERN COMA', 37: 'EASTERN DAPPLE WHITE', 38: 'EASTERN PINE ELFIN', 39: 'ELBOWED PIERROT', 40: 'EMPEROR GUM MOTH', 41: 'GARDEN TIGER MOTH', 42: 'GIANT LEOPARD MOTH', 43: 'GLITTERING SAPPHIRE', 44: 'GOLD BANDED', 45: 'GREAT EGGFLY', 46: 'GREAT JAY', 47: 'GREEN CELLED CATTLEHEART', 48: 'GREEN HAIRSTREAK', 49: 'GREY HAIRSTREAK', 50: 'HERCULES MOTH', 51: 'HUMMING BIRD HAWK MOTH', 52: 'INDRA SWALLOW', 53: 'IO MOTH', 54: 'Iphiclus sister', 55: 'JULIA', 56: 'LARGE MARBLE', 57: 'LUNA MOTH', 58: 'MADAGASCAN SUNSET MOTH', 59: 'MALACHITE', 60: 'MANGROVE SKIPPER', 61: 'MESTRA', 62: 'METALMARK', 63: 'MILBERTS TORTOISESHELL', 64: 'MONARCH', 65: 'MOURNING CLOAK', 66: 'OLEANDER HAWK MOTH', 67: 'ORANGE OAKLEAF', 68: 'ORANGE TIP', 69: 'ORCHARD SWALLOW', 70: 'PAINTED LADY', 71: 'PAPER KITE', 72: 'PEACOCK', 73: 'PINE WHITE', 74: 'PIPEVINE SWALLOW', 75: 'POLYPHEMUS MOTH', 76: 'POPINJAY', 77: 'PURPLE HAIRSTREAK', 78: 'PURPLISH COPPER', 79: 'QUESTION MARK', 80: 'RED ADMIRAL', 81: 'RED CRACKER', 82: 'RED POSTMAN', 83: 'RED SPOTTED PURPLE', 84: 'ROSY MAPLE MOTH', 85: 'SCARCE SWALLOW', 86: 'SILVER SPOT SKIPPER', 87: 'SIXSPOT BURNET MOTH', 88: 'SLEEPY ORANGE', 89: 'SOOTYWING', 90: 'SOUTHERN DOGFACE', 91: 'STRAITED QUEEN', 92: 'TROPICAL LEAFWING', 93: 'TWO BARRED FLASHER', 94: 'ULYSES', 95: 'VICEROY', 96: 'WHITE LINED SPHINX MOTH', 97: 'WOOD SATYR', 98: 'YELLOW SWALLOW TAIL', 99: 'ZEBRA LONG WING'}

    for img_name in os.listdir(test_img_dir):
        img_path = os.path.join(test_img_dir, img_name)
        image = Image.open(img_path).convert("RGB")
        image_tensor = transform(image).unsqueeze(0).to(device)

        # Generate Predictions
        with torch.no_grad():
            output = model(image_tensor)
            pred_label = torch.argmax(output, dim=1).item()
            pred_class = class_labels[pred_label]

        image_names.append(img_name)
        labels.append(pred_class)

        # Segmentation Maps
        grad_cam_extractor = GradCamExtractor(model=model, target_layer=model.layer3[-1].conv2)
        importance_map = grad_cam_extractor.compute_grad_cam(image_tensor, pred_label)
        
        refined_mask = postprocess_mask(importance_map)  # Refine the raw Grad-CAM output
        
        # Save segmentation map as an image file in "seg_maps" directory
        seg_map_path = os.path.join("seg_maps", img_name)
        cv2.imwrite(seg_map_path, refined_mask)

    submission_df = pd.DataFrame({"image_name": image_names, "label": labels})
    submission_df.to_csv("submission.csv", index=False)
    
    print("Predictions saved to submission.csv")
    print("Segmentation maps saved in seg_maps/ directory.")

if __name__ == "__main__":
    
    if len(sys.argv) != 3:
        print("Usage: python evaluate.py <model_ckpt path> <test-imgs dir>")
        sys.exit(1)

    model_ckpt_dir = sys.argv[1]
    test_imgs_dir = sys.argv[2]

    if not model_ckpt_dir.endswith('.pth'):
        model_ckpt_dir = os.path.join(model_ckpt_dir, "best_resnet.pth")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    state_dict = torch.load(model_ckpt_dir, map_location=device)
    model = ResNet(n=2, num_classes=100)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    predict(model, test_imgs_dir)
