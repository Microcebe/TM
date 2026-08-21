import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import os
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path

# Configurable locations (defaults are relative to the current working directory)
DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", "./results"))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# hyper-parameters
n_epochs = 20
batch_size = 32
lr = 0.002

run_number = 14
hyperparameters_text = f"""
Epochs : {n_epochs}\t
Learning Rate: {lr}\t
Batch Size: {batch_size}\t
Model Architecture: ConvNet\t
Optimizer: Adam\t
Others : transfer learning from CIFAR-100 run_13"""

PATH = RESULTS_DIR / "cifar100"
os.makedirs(PATH / f"run_{run_number}", exist_ok=True)

# Track models performance
writer = SummaryWriter(str(PATH / f"run_{run_number}"))

# Dataset transformation
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.RandomAffine(0, shear=10, scale=(0.8, 1.2)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# CIFAR100: 60000 32x32 color images in 100 classes, with 600 images per class

train_dataset = torchvision.datasets.CIFAR100(root=str(DATA_DIR),  # 50000 samples
                                              train=True,
                                              download=True,
                                              transform=transform_train)

test_dataset = torchvision.datasets.CIFAR100(root=str(DATA_DIR),   # 10000 samples
                                             train=False,
                                             download=True,
                                             transform=transform)

train_loader = torch.utils.data.DataLoader(train_dataset,       # divides in batches of 32 -> 1563 batches
                                           batch_size=batch_size,
                                           shuffle=True)

test_loader = torch.utils.data.DataLoader(test_dataset,         # 313 batches
                                          batch_size=batch_size,
                                          shuffle=True)

# CIFAR-100 classes
classes = train_dataset.classes

# Model definition
class Convnet(nn.Module):
    def __init__(self):
        super(Convnet, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.conv5 = nn.Conv2d(256, 512, 3, padding=1)  # new architecture 2
        self.bn5 = nn.BatchNorm2d(512)
        self.conv6 = nn.Conv2d(512, 512, 3, padding=1)  # new architecture 2
        self.bn6 = nn.BatchNorm2d(512)
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(512, 256)
        self.fc2 = nn.Linear(256, 128)  # new architecture 2
        self.fc3 = nn.Linear(128, 64)   # new architecture 2
        self.dropout = nn.Dropout(0.5)
        self.fc4 = nn.Linear(64, 100)   # Output 100 classes for CIFAR-100 !!!!
    
    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.relu(self.bn5(self.conv5(x)))
        x = self.pool(self.bn6(self.conv6(x)))
        x = self.global_avg_pool(x)
        x = x.view(-1, 512)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.dropout(x)
        x = self.fc4(x)
        return x

class SimplerConvNet(nn.Module):
    def __init__(self):
        super(SimplerConvNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv3 = nn.Conv2d(128, 256, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.global_avg_pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x 
     
class Convnet2(nn.Module):
    def __init__(self):
        super(Convnet, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.conv4 = nn.Conv2d(128, 256, 3, padding=1)
        self.pool4 = nn.MaxPool2d(2, 2)
        self.conv5 = nn.Conv2d(256, 512, 3, padding=1)  # new architecture 2
        self.pool5 = nn.MaxPool2d(2, 2)
        self.conv6 = nn.Conv2d(512, 512, 3, padding=1)  # new architecture 2
        # self.pool6 = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(512, 256)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, 256)  # new architecture 2
        self.dropout2 = nn.Dropout(0.5)
        self.fc3 = nn.Linear(256, 100)  # new architecture 2   # Output 100 classes for CIFAR-100
    
    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = self.pool3(F.relu(self.conv3(x)))
        x = self.pool4(F.relu(self.conv4(x)))
        x = self.pool5(F.relu(self.conv5(x)))
        # x = self.pool6(F.relu(self.conv6(x)))
        x = F.relu(self.conv6(x)) 
        x = x.view(-1,512)
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        x = F.relu(self.fc3(x))
        return x

# Initialize model
model = SimplerConvNet()

#transfer learning -> we need to modify the outpout layer(64,10) to match the new output (64,100)

# Load CIFAR-10 model state dict

# cifar10_model_path = RESULTS_DIR / "cifar10" / "run_28" / "best_model.pth"
# cifar10_state_dict = torch.load(cifar10_model_path)

# # Modify the CIFAR-10 state dict to ignore the output layer
# filtered_state_dict = {k: v for k, v in cifar10_state_dict.items() if "fc" not in k}

# # Load the modified state dict into the model (ignoring the final layer)
# model.load_state_dict(filtered_state_dict, strict=False)

# # Initialize the final layer
model.fc = nn.Linear(256, 100)  # Output 100 classes for CIFAR-100
# model.load_state_dict(torch.load(PATH / "run_13" / "best_model.pth"))
model.to(device)

loss = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr)
# scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min')

# Model tracking
inputs, labels = next(iter(train_loader))
writer.add_graph(model, inputs.to(device))
writer.add_text("Hyperparameters", hyperparameters_text, 0)

def train():
    train_total, validation_total = 0, 0
    train_correct, validation_correct = 0, 0
    train_loss_sum, validation_loss_sum = 0, 0

    print(f"Starting training with {device}...")
    
    for epoch in range(n_epochs):
        model.train()
        
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            l = loss(outputs, labels)
            l.backward()

            optimizer.step()
            optimizer.zero_grad()
            
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

            train_loss_sum += l.item()
            step_acc = 100 * train_correct / train_total
            
            if (i+1)%100 ==0 : #every 100 batch -> 15 values per epoch
                print(f"Epoch {epoch+1} : step [{i+1}/{len(train_loader)}] , loss [{l.item():.3f}]")
                writer.add_scalars('Loss', {'Training': train_loss_sum/100}, epoch*len(train_loader)+i)
                writer.add_scalars('Accuracy', {'Training': step_acc}, epoch*len(train_loader)+i)
                train_loss_sum = 0
        
        model.eval()
        best_validation_acc = 0
        acc_sum = 0
        with torch.no_grad():
            for i, (images, labels) in enumerate(test_loader):
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                l = loss(outputs, labels)

                _, predicted = torch.max(outputs, 1)
                validation_correct += (predicted == labels).sum().item()
                validation_total += labels.size(0)

                validation_loss_sum += l.item()
                
                acc = 100 * validation_correct / validation_total
                acc_sum += acc

            if acc_sum / len(test_loader) > best_validation_acc:
                best_validation_acc = acc_sum / len(test_loader)
                torch.save(model.state_dict(), PATH / f"run_{run_number}" / "best_model.pth")
                torch.save(optimizer.state_dict(), PATH / f"run_{run_number}" / "best_optimizer.pth")
        
        writer.add_scalars('Loss', {'Validation': validation_loss_sum/len(test_loader)}, (epoch+1)*len(train_loader))
        writer.add_scalars('Accuracy', {'Validation': acc_sum/len(test_loader)}, (epoch+1)*len(train_loader))
        validation_loss_sum=0

    print("Training done successfully")

train()
writer.close()


def show_batch_predictions():
    
    # Get a batch of images
    images, labels = next(iter(test_loader))
    images, labels = images.to(device), labels.to(device)
    
    # Make predictions
    with torch.no_grad():
        outputs = model(images)
    _, predicted = torch.max(outputs, 1)

    # Number of images to display
    num_images = min(len(images), 16)  # Show up to 16 images from the batch

    # Create a grid of subplots
    fig, axes = plt.subplots(nrows=int(np.sqrt(num_images)), ncols=int(np.sqrt(num_images)), figsize=(10,10))

    # Flatten axes array for easy access (in case of a single row/column)
    axes = axes.flatten()

    for i in range(num_images):
        ax = axes[i]
        img = images[i] / 2 + 0.5     # unnormalize
        img = img.cpu().numpy()
        ax.imshow(np.transpose(img, (1, 2, 0)))
        ax.set_title(f'Predicted: {classes[predicted[i]]}\nActual: {classes[labels[i]]}')
        ax.axis('off')

    plt.tight_layout()
    plt.show()

# show_batch_predictions()