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
lr = 0.001

run_number=28
hyperparameters_text = f"""
Epochs : {n_epochs}\t
Learning Rate: {lr}\t
Batch Size: {batch_size}\t
Model Architecture: SimplerConvNet\t
Optimizer: Adam\t
Others :  SimplerConvNet from run_24, data augmentation"""

PATH = RESULTS_DIR / "cifar10"
os.makedirs(PATH / f"run_{run_number}", exist_ok=True)

#track models performance
writer = SummaryWriter(str(PATH / f"run_{run_number}"))


#dataset has PILImage images of range [0,1]
#we transform them to Tensor of normalised range [-1,1]
transform = transforms.Compose(
    [transforms.ToTensor(),
     transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]) #mean and standard deviation ***do more research***

#data augmentation after trainingtest1batchnorm
transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.RandomAffine(0, shear=10, scale=(0.8, 1.2)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

#CIFAR10: 60000 32x32 color images in 10 classes, with 6000 images per class

train_dataset = torchvision.datasets.CIFAR10(root=str(DATA_DIR),  # 50000 samples
                                             train=True,
                                             download=True,
                                             transform=transform_train)

test_dataset = torchvision.datasets.CIFAR10(root=str(DATA_DIR),   # 10000 samples
                                             train=False,
                                             download=True,
                                             transform=transform)

train_loader = torch.utils.data.DataLoader(train_dataset,       #divides in batches of 32 -> 1563 batches
                                      batch_size=batch_size,
                                      shuffle=True)

test_loader = torch.utils.data.DataLoader(test_dataset,         # 313 batches
                                      batch_size=batch_size, 
                                      shuffle=True)

classes= ('plane' , 'car' , 'bird' , 'cat' , 'deer' , 'dog' , 'frog' , 'horse' , 'ship' , 'truck')

# # adding a single batch of inputs to the TensorBoard writer
# # Fetch a batch of images and labels
# images, labels = next(iter(test_loader))

# # Make a grid from batch
# img_grid = torchvision.utils.make_grid(images)

# # Write to tensorboard
# writer.add_image('Example batch', img_grid)

class Convnet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1=nn.Conv2d(3,32,3)#***do more research***
        self.pool = nn.MaxPool2d(2,2)
        self.conv2 = nn.Conv2d(32,64,3)
        self.conv3 = nn.Conv2d(64,64,3)
        # self.dropout = nn.Dropout(0.5) #added dropout layer after trainingtest2 to prevent over-fitting -> didnt work
        self.fc1 = nn.Linear(64*4*4, 64)
        self.fc2 = nn.Linear(64,10)

    def forward(self,x):
        #N,3,32,32
        x=F.relu(self.conv1(x)) # N,32,30,30
        x=self.pool(x)          # N,32,15,15
        x=F.relu(self.conv2(x)) # N,64,13,13
        x=self.pool(x)          # N,64,6,6
        x=F.relu(self.conv3(x)) # N,64,4,4
        x=torch.flatten(x,1)    # N,1024
        x=F.relu(self.fc1(x))   # N,64
        x=self.fc2(x)           # N,10
        return x

#new architecture
class Convnet2(nn.Module):
    def __init__(self):
        super(Convnet2, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.conv5 = nn.Conv2d(256, 512, 3, padding=1) # new architecture 2
        self.bn5 = nn.BatchNorm2d(512)
        self.conv6 = nn.Conv2d(512, 512, 3, padding=1) # new architecture 2
        self.bn6 = nn.BatchNorm2d(512)
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(512, 256)
        self.fc2 = nn.Linear(256, 128)  # new architecture 2
        self.fc3 = nn.Linear(128,64)    # new architecture 2
        self.dropout = nn.Dropout(0.5)
        self.fc4 = nn.Linear(64, 10)
    
    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x= F.relu(self.bn5(self.conv5(x)))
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

model=SimplerConvNet()
# model.load_state_dict(torch.load(PATH / 'trainingtest2' / 'best_model.pth'))
# model.load_state_dict(torch.load(PATH / "run_24" / "best_model.pth"))
model.to(device)

loss=nn.CrossEntropyLoss()

optimizer= torch.optim.Adam(model.parameters(),lr)
# optimizer.load_state_dict(torch.load(PATH / 'best_model.pth'))


#adding weight decay after trainingtest2withdropout
# optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4) #didnt work
#adding scheduler after trainingtest3dataaugmentation
# scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=32, gamma=0.1)
# scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min')
#Model tracking
# Get a batch of inputs
inputs, labels = next(iter(train_loader))
# Add the model graph, only pass inputs (not labels)
writer.add_graph(model, inputs.to(device))
# Add informations about the run
writer.add_text("Hyperparameters",  hyperparameters_text,0 )

def train():
    
    train_total,validation_total=0,0
    train_correct,validation_correct=0,0
    train_loss_sum,validation_loss_sum=0,0

    
    print(f"Starting training with {device}...")
    
    for epoch in range (n_epochs) :

        # Training Phase
        
        model.train()
        
        for i, (images,labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)

            outputs= model(images)

            l=loss(outputs,labels)
            l.backward()


            optimizer.step()
            optimizer.zero_grad()
            
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

            train_loss_sum += l.item() #sum to get mean every ten batch
            step_acc = 100 * train_correct / train_total
            
            if (i+1)%100 ==0 : #every 100 batch -> 15 values per epoch
                print(f"Epoch {epoch+1} : step [{i+1}/{len(train_loader)}] , loss [{l.item():.3f}]")
                writer.add_scalars('Loss', {'Training': train_loss_sum/100}, epoch*len(train_loader)+i)
                writer.add_scalars('Accuracy', {'Training': step_acc}, epoch*len(train_loader)+i)
                
                train_loss_sum=0

            
                
        
        # Validation Phase -> no BP
        
        model.eval()
        best_validation_acc=0
        acc_sum=0
        with torch.no_grad():

            for i,(images,labels) in enumerate(test_loader):
                images = images.to(device)
                labels= labels.to(device)

                outputs= model(images)

                l=loss(outputs,labels)

                _,predicted = torch.max(outputs, 1)
                validation_correct+= (predicted==labels).sum().item()
                validation_total+=labels.size(0)

                validation_loss_sum+=l.item()
                
                acc=100*validation_correct/validation_total
                acc_sum+=acc

               

            if acc_sum/len(test_loader) > best_validation_acc :
                best_validation_acc=acc_sum/len(test_loader)
                torch.save(model.state_dict(), PATH / f"run_{run_number}" / "best_model.pth")
                torch.save(optimizer.state_dict(), PATH / f"run_{run_number}" / "best_optmizer.pth")
                
                
        
        #plot validation at the end of each epoch
        writer.add_scalars('Loss', {'Validation': validation_loss_sum/len(test_loader)}, (epoch+1)*len(train_loader))
        writer.add_scalars('Accuracy', {'Validation': acc_sum/len(test_loader)}, (epoch+1)*len(train_loader))
        validation_loss_sum=0

        #adding scheduler after trainingtest3dataaugmentation
            # scheduler.step()

    print("Training done succesfully")


train()
writer.close()

#Display multiple test images and their predicted classes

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

#show images with data augmentation
def show_augmented_images():
    # Get a batch of images from the train loader (with transform_train applied)
    images, labels = next(iter(train_loader))
    
    # Number of images to display
    num_images = min(len(images), 16)  # Show up to 16 images from the batch

    # Create a grid of subplots
    fig, axes = plt.subplots(nrows=int(np.sqrt(num_images)), ncols=int(np.sqrt(num_images)), figsize=(10, 10))

    # Flatten axes array for easy access (in case of a single row/column)
    axes = axes.flatten()

    for i in range(num_images):
        ax = axes[i]
        img = images[i] / 2 + 0.5  # unnormalize (from [-1, 1] back to [0, 1])
        img = img.cpu().numpy()
        ax.imshow(np.transpose(img, (1, 2, 0)))  # Convert from Tensor (C, H, W) to (H, W, C)
        ax.set_title(f'Label: {classes[labels[i]]}')
        ax.axis('off')

    plt.tight_layout()
    plt.show()

# show_augmented_images()