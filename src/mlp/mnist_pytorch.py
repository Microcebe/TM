import torch
import torchvision
import torch.nn as nn
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import os
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path

# Configurable locations (defaults are relative to the current working directory)
DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", "./results"))

device = ("cuda" if torch.cuda.is_available() else "cpu")

#hyper-parameters

n_epochs = 10
batch_size = 100
lr= 0.001

run_number=12
hyperparameters_text = f"""
Epochs : {n_epochs}\t
Learning Rate: {lr}\t
Batch Size: {batch_size}\t
Model Architecture: ConvNet\t
Optimizer: Adam\t
Others :  advanced architecture, 2 layers (784,500)(500,10)"""

PATH = RESULTS_DIR / "mnist_pytorch"
os.makedirs(PATH / f"run_{run_number}", exist_ok=True)

#Track model's performance
writer = SummaryWriter(str(PATH / f"run_{run_number}"))

train_dataset = torchvision.datasets.MNIST(root=str(DATA_DIR),
                                      train=True,
                                      transform=transforms.ToTensor(),
                                      download=True)

test_dataset = torchvision.datasets.MNIST(root=str(DATA_DIR),
                                          train=False,
                                          transform=transforms.ToTensor(),
                                          download=True)



train_loader = torch.utils.data.DataLoader(dataset=train_dataset,
                                              batch_size=batch_size,
                                              shuffle=True)

test_loader = torch.utils.data.DataLoader(dataset=test_dataset,
                                              batch_size=batch_size,
                                              shuffle=False)

class NN(nn.Module):
    def __init__(self) :
        super(NN,self).__init__()
        self.L1= nn.Linear(784,500)
        self.relu=nn.ReLU()
        self.L2=nn.Linear(500,10)

    def forward(self,x) :
        out= self.L1(x)
        out= self.relu(out)
        out = self.L2(out)
        return out

#base architecture

# class NN(nn.Module):
#     def __init__(self) :
#         super(NN,self).__init__()
#         self.L1= nn.Linear(784,10)
#         self.relu1=nn.ReLU()
#         self.L2=nn.Linear(10,10)
#         self.relu2=nn.ReLU()
#         self.L3=nn.Linear(10,10)

#     def forward(self,x) :
#         out = self.L1(x)
#         out = self.relu1(out)
#         out = self.L2(out)
#         out = self.relu2(out)
#         out = self.L3(out)
#         return out

model=NN()
# model.load_state_dict(torch.load(PATH / "run_9" / "best_model.pth"))
model.to(device)

loss = nn.CrossEntropyLoss() #loss for classification
optimizer= torch.optim.Adam(params=model.parameters(),lr=lr)
# scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)

#Model tracking
# Get a batch of inputs
inputs, labels = next(iter(train_loader))
#reshape
inputs_reshaped = inputs.reshape(-1, 28*28).to(device)  # Reshape to [batch_size, 784]
# Add the model graph, only pass inputs (not labels)
writer.add_graph(model, inputs_reshaped.to(device))
#add info about the run
writer.add_text("Hyperparameters",  hyperparameters_text,0 )


def train():
   
    train_total,validation_total=0,0
    train_correct,validation_correct=0,0
    train_loss_sum,validation_loss_sum=0,0

    print(f"Training using {device} ...")
    for epoch in range(n_epochs):
        
        model.train()

        for i, (images, labels) in enumerate(train_loader):
            #origin shapes [100,28,28,1]
            #desired shapes [100,784]
            images=images.reshape([-1,28*28]).to(device)
            labels=labels.to(device)
            
            #forward
            outputs =model(images)
            
            #loss
            l = loss(outputs, labels)

            #backprop
            l.backward()

            #update
            optimizer.step()

            #reset
            optimizer.zero_grad()

            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

             
            step_acc = 100 * train_correct / train_total

            # scheduler.step()

            writer.add_scalars('Loss', {'Training': l.item()}, epoch*len(train_loader)+i)
            writer.add_scalars('Accuracy', {'Training': step_acc}, epoch*len(train_loader)+i)

            train_loss_sum=0
    
        model.eval()
        best_validation_acc=0
        acc_sum=0
        with torch.no_grad():

            for images, labels in test_loader :
                images=images.reshape([-1,28*28]).to(device)
                labels=labels.to(device)
                
                outputs=model(images)

                #max returns (output_value, index)
                _,predicted = torch.max(outputs, 1)
                validation_correct+= (predicted==labels).sum().item()
                validation_total+=labels.size(0)

                validation_loss_sum+=l.item()
                    
                acc=100*validation_correct/validation_total
                
                writer.add_scalars('Loss', {'Validation': l.item()}, (epoch) * len(train_loader) + i)
                writer.add_scalars('Accuracy', {'Validation': acc}, (epoch) * len(train_loader) + i)

            if acc_sum/len(test_loader) > best_validation_acc :
                best_validation_acc=acc_sum/len(test_loader)
                torch.save(model.state_dict(), PATH / f"run_{run_number}" / "best_model.pth")
                torch.save(optimizer.state_dict(), PATH / f"run_{run_number}" / "best_optmizer.pth")

        validation_loss_sum=0
    
    print("Training done succesfully")

train()


       
        
