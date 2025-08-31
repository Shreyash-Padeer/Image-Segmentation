# python train.py <train_data dir> <model_ckpt dir>
# python train.py "/home/scai/mtech/aib242800/scratch/AIL721/A2/Butterfly/train"  "./"

# Imports
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torch.utils.data as data
import os
import time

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

def train_model(train_dir, model_ckpt_dir, n=2, num_classes=100, batch_size=32, epochs=33, lr=0.3, time_limit=3400):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start_time = time.time()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dataset = datasets.ImageFolder(root=train_dir, transform=transform)
    train_loader = data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)

    model = ResNet(n=n, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.7659216903009354, weight_decay=0.0002276323590228577)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=13, gamma= 0.2978040818476435)

    for epoch in range(epochs):
        if time.time() - start_time > time_limit:
            print("TLE!! Stopping training.")
            torch.save(model.state_dict(), os.path.join(model_ckpt_dir,"best_resnet.pth"))
            print("Model Saved!")
            break
        
        model.train()
        running_loss = 0.0
        correct, total = 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_acc = correct / total
        train_loss = running_loss / len(train_loader)
        
        print(f"Epoch [{epoch+1}/{epochs}] - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        scheduler.step()

        if (epoch+1)%8==0:
            torch.save(model.state_dict(), os.path.join(model_ckpt_dir,"best_resnet.pth"))
            print("Model Saved!")

    torch.save(model.state_dict(), os.path.join(model_ckpt_dir,"best_resnet.pth"))
    print("Model Saved!")

if __name__ == "__main__":
    set_seed(42)

    if len(sys.argv) != 3:
        print("Usage: python train.py <train_data dir> <model_ckpt dir>")
        sys.exit(1)

    train_dataset_dir = sys.argv[1]
    model_ckpt_dir = sys.argv[2]

    train_model(train_dataset_dir, model_ckpt_dir)

    

