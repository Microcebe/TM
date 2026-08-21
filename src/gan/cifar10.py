
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim as optim
import torch.utils.data
import torchvision.transforms as transforms
import torchvision.datasets
import torchvision.utils as vutils
import matplotlib.pyplot as plt
from pathlib import Path

# Configurable locations (defaults are relative to the current working directory)
DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", "./results"))

DATA_PATH = DATA_DIR
PATH = RESULTS_DIR / "gan_cifar10"
os.makedirs(PATH / "images", exist_ok=True)
batch_size = 128
IMAGE_CHANNEL = 3
Z_DIM = 100
G_HIDDEN = 64
X_DIM = 64
D_HIDDEN = 64
n_epochs = 20
REAL_LABEL = 1
FAKE_LABEL = 0
lr = 2e-4


device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset= torchvision.datasets.CIFAR10(root=str(DATA_PATH), download=True,
                     transform=transforms.Compose([
                     transforms.Resize(X_DIM),
                     transforms.ToTensor(),
                     transforms.Normalize((0.5,), (0.5,))
                     ]))

dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

# random initial weights lead to saturation
def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        m.weight.data.normal_(0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        m.weight.data.normal_(1.0, 0.02)
        m.bias.data.fill_(0)

class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        # input layer
        self.conv1=nn.ConvTranspose2d(Z_DIM, G_HIDDEN * 8, 4, 1, 0, bias=False)#transpose to expand tensor instead of decreasing
        self.bn1=nn.BatchNorm2d(G_HIDDEN * 8)
            # 1st hidden layer
        self.conv2=nn.ConvTranspose2d(G_HIDDEN * 8, G_HIDDEN * 4, 4, 2, 1, bias=False)
        self.bn2=nn.BatchNorm2d(G_HIDDEN * 4)
            # 2nd hidden layer
        self.conv3=nn.ConvTranspose2d(G_HIDDEN * 4, G_HIDDEN * 2, 4, 2, 1, bias=False)
        self.bn3=nn.BatchNorm2d(G_HIDDEN * 2)
            # 3rd hidden layer
        self.conv4=nn.ConvTranspose2d(G_HIDDEN * 2, G_HIDDEN, 4, 2, 1, bias=False)
        self.bn4=nn.BatchNorm2d(G_HIDDEN)
            # output layer
        self.conv5=nn.ConvTranspose2d(G_HIDDEN, IMAGE_CHANNEL, 4, 2, 1, bias=False)
    
    def forward(self,x):
        x=F.relu(self.bn1(self.conv1(x)))
        x=F.relu(self.bn2(self.conv2(x)))
        x=F.relu(self.bn3(self.conv3(x)))
        x=F.relu(self.bn4(self.conv4(x)))
        x=torch.tanh(self.conv5(x))
        return x

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
            
        self.conv1=nn.Conv2d(IMAGE_CHANNEL, D_HIDDEN, 4, 2, 1, bias=False)
        self.conv2=nn.Conv2d(D_HIDDEN, D_HIDDEN * 2, 4, 2, 1, bias=False)
        self.bn1=nn.BatchNorm2d(D_HIDDEN * 2)
        self.conv3=nn.Conv2d(D_HIDDEN * 2, D_HIDDEN * 4, 4, 2, 1, bias=False)
        self.bn2=nn.BatchNorm2d(D_HIDDEN * 4)
        self.conv4=nn.Conv2d(D_HIDDEN * 4, D_HIDDEN * 8, 4, 2, 1, bias=False)
        self.bn3=nn.BatchNorm2d(D_HIDDEN * 8)
        self.conv5=nn.Conv2d(D_HIDDEN * 8, 1, 4, 1, 0, bias=False)

    def forward(self,x):
        x=F.leaky_relu(self.conv1(x),0.2,inplace=True)
        x=F.leaky_relu(self.bn1(self.conv2(x)),0.2,inplace=True)
        x=F.leaky_relu(self.bn2(self.conv3(x)),0.2,inplace=True)
        x=F.leaky_relu(self.bn3(self.conv4(x)),0.2,inplace=True)
        x=torch.sigmoid(self.conv5(x))
        return x.view(-1,1).squeeze(1) #removes unnecessary 1x1x1

netG = Generator().to(device)
netG.apply(weights_init)
netD= Discriminator().to(device)
netD.apply(weights_init)


loss = nn.BCELoss()

# create batch of latent vectors used to visualize the progression of the generator
viz_noise = torch.randn(batch_size, Z_DIM, 1, 1, device=device)

# setup Adam optimizers for both G and D
optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(0.5, 0.999))
optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(0.5, 0.999))

def train():
    print(f"Starting training with {device}...")

    img_list = []
    G_losses = []
    D_losses = []
    iters = 0

    for epoch in range(n_epochs):
        for i,data in enumerate(dataloader):


            #--Update D with real data--

            #zero the gradients first because 2 accumulated passes through network
            netD.zero_grad() 
            #format real batch
            real = data[0].to(device)
            b_size = real.size(0)
            label=torch.full((b_size,), REAL_LABEL, dtype=torch.float, device=device) #create a tensor full of ones of shape b_size, (b_size,) to create a tuple with one element because full doesnt take in integer as shape
            #forward pass real batch through D
            output = netD(real).view(-1) #creates new flattened tensor with same content and removes unnecessary 1x1x1
            #loss and gradients on real batch
            lD_real = loss(output,label)
            
            lD_real.backward()
            D_x = output.mean().item()


            #--Update D with fake data--

            #Generate batch of noise (latent vectors)
            noise=torch.randn(b_size,Z_DIM,1,1,device=device)
            #Generate fake image batch with G
            fake = netG(noise)
            label.fill_(FAKE_LABEL)
            #Pass fake batch throug D and classify
            output = netD(fake.detach()).view(-1) #detach -> new tensor which doesnt require gradient
            #Calculate D loss on fake batch
            lD_fake=loss(output,label)
            #Fake data gradients summed with previous real data gradients
            lD_fake.backward()
            D_G_z1=output.mean().item()
            #D loss
            lD = lD_real + lD_fake
            #update D
            optimizerD.step()


            #--Update G with fake data--

            netG.zero_grad()
            label.fill_(REAL_LABEL)
            #new fake data pass through D as it's just been updated
            output=netD(fake).view(-1)
            # Loss and gradients
            lG=loss(output,label)
            lG.backward()
            D_G_z2 = output.mean().item()
            
            optimizerG.step()


            #--Track model--

            if i % 50 == 0:
                print(f"[{epoch+1}/{n_epochs}][{i}/{len(dataloader)}]\tLoss_D: {lD.item():.3f}\tLoss_G: {lG.item():.3f}")
           
        #plot and save fake images every epoch
        with torch.no_grad():
            fake = netG(viz_noise).detach().cpu()
        plt.figure(figsize=(8,8))
        plt.axis("off")
        plt.title("Fake Images")
        plt.imshow(np.transpose(vutils.make_grid(fake, padding=2, normalize=True),(1,2,0)))
        plt.savefig(PATH / "images" / f"epoch_{epoch+1}.png")
        plt.close()

        torch.save(netD.state_dict(), PATH / "best_model1D.pth")
        torch.save(netG.state_dict(), PATH / "best_model1G.pth")

if __name__=='__main__':
    train()
    

           