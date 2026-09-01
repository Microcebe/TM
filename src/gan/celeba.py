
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
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path

# Configurable locations (defaults are relative to the current working directory)
DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", "./results"))

DATA_PATH = DATA_DIR
PATH = RESULTS_DIR / "gan_celeba"
os.makedirs(PATH / "images", exist_ok=True)
os.makedirs(PATH / "models", exist_ok=True)
os.makedirs(PATH / "loss_plots", exist_ok=True)
batch_size = 128
IMAGE_CHANNEL = 3
Z_DIM = 128
G_HIDDEN = 64
X_DIM = 64
D_HIDDEN = 64
n_epochs = 200
REAL_LABEL = 1
FAKE_LABEL = 0
lr = 2e-4
stats = (0.5, 0.5, 0.5), (0.5,0.5,0.5)

#better quality
# Z_DIM = 256
# X_DIM = 128
# G_HIDDEN = 128
# D_HIDDEN = 128

run_number = 9
hyperparameters_text = f"""
Epochs : {n_epochs}\t
Learning Rate: {lr}\t
Batch Size: {batch_size}\t
Model Architecture: ConvNet\t
Optimizer: Adam\t
Others : """


device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset= torchvision.datasets.CelebA(root=str(DATA_PATH), download=False,
                     transform=transforms.Compose([
                     transforms.Resize(X_DIM),
                     transforms.CenterCrop(X_DIM),
                     transforms.ToTensor(),
                     transforms.Normalize(*stats)
                     ]))

dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=1,pin_memory=True)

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

#generator with better quality
# class Generator(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.net = nn.Sequential(
#             # Input: Z_DIM x 1 x 1
#             nn.ConvTranspose2d(Z_DIM, G_HIDDEN * 16, 4, 1, 0, bias=False),  # 4x4
#             nn.BatchNorm2d(G_HIDDEN * 16),
#             nn.ReLU(True),

#             nn.ConvTranspose2d(G_HIDDEN * 16, G_HIDDEN * 8, 4, 2, 1, bias=False),  # 8x8
#             nn.BatchNorm2d(G_HIDDEN * 8),
#             nn.ReLU(True),

#             nn.ConvTranspose2d(G_HIDDEN * 8, G_HIDDEN * 4, 4, 2, 1, bias=False),  # 16x16
#             nn.BatchNorm2d(G_HIDDEN * 4),
#             nn.ReLU(True),

#             nn.ConvTranspose2d(G_HIDDEN * 4, G_HIDDEN * 2, 4, 2, 1, bias=False),  # 32x32
#             nn.BatchNorm2d(G_HIDDEN * 2),
#             nn.ReLU(True),

#             nn.ConvTranspose2d(G_HIDDEN * 2, G_HIDDEN, 4, 2, 1, bias=False),  # 64x64
#             nn.BatchNorm2d(G_HIDDEN),
#             nn.ReLU(True),

#             nn.ConvTranspose2d(G_HIDDEN, IMAGE_CHANNEL, 4, 2, 1, bias=False),  # 128x128
#             nn.Tanh()
#         )

#     def forward(self, x):
#         return self.net(x)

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
# disctimianator with better quality
# class Discriminator(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.net = nn.Sequential(
#             # Input: 3 x 128 x 128
#             nn.Conv2d(IMAGE_CHANNEL, D_HIDDEN, 4, 2, 1, bias=False),  # 64x64
#             nn.LeakyReLU(0.2, inplace=True),

#             nn.Conv2d(D_HIDDEN, D_HIDDEN * 2, 4, 2, 1, bias=False),  # 32x32
#             nn.BatchNorm2d(D_HIDDEN * 2),
#             nn.LeakyReLU(0.2, inplace=True),

#             nn.Conv2d(D_HIDDEN * 2, D_HIDDEN * 4, 4, 2, 1, bias=False),  # 16x16
#             nn.BatchNorm2d(D_HIDDEN * 4),
#             nn.LeakyReLU(0.2, inplace=True),

#             nn.Conv2d(D_HIDDEN * 4, D_HIDDEN * 8, 4, 2, 1, bias=False),  # 8x8
#             nn.BatchNorm2d(D_HIDDEN * 8),
#             nn.LeakyReLU(0.2, inplace=True),

#             nn.Conv2d(D_HIDDEN * 8, D_HIDDEN * 16, 4, 2, 1, bias=False),  # 4x4
#             nn.BatchNorm2d(D_HIDDEN * 16),
#             nn.LeakyReLU(0.2, inplace=True),

#             nn.Conv2d(D_HIDDEN * 16, 1, 4, 1, 0, bias=False),  # 1x1
#             nn.Sigmoid()
#         )

#     def forward(self, x):
#         return self.net(x).view(-1)

netG = Generator().to(device)
netG.apply(weights_init)
netD= Discriminator().to(device)
netD.apply(weights_init)

loss = nn.BCELoss()

# Create batch of latent vectors used to visualize the progression of the generator
viz_noise = torch.randn(32, Z_DIM, 1, 1, device=device)

# Setup Adam optimizers for both G and D
optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(0.5, 0.999))
optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(0.5, 0.999))


def train():
    print(f"Starting training with {device}...")

    img_list = []
    G_losses = 0
    D_losses = 0
    mean_G_losses = []
    mean_D_losses = []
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

            # Save Losses for plotting later
            G_losses += lG.item()
            D_losses += lD.item()


            #--Track model--

            if i % 100 == 0:
                print(f"[{epoch+1}/{n_epochs}][{i}/{len(dataloader)}]\tLoss_D: {lD.item():.3f}\tLoss_G: {lG.item():.3f}")
                mean_G_losses.append(G_losses/100)
                mean_D_losses.append(D_losses/100)
                G_losses = 0
                D_losses = 0
            

        #plot and save fake images every epoch
        with torch.no_grad():
            fake = netG(viz_noise).detach().cpu()
        plt.figure(figsize=(8,8))
        plt.axis("off")
        plt.imshow(np.transpose(vutils.make_grid(fake, padding=2, normalize=True),(1,2,0)))
        plt.savefig(PATH / "images" / f"run{run_number}epoch_{epoch+1}.png")
        plt.close()

        torch.save(netD.state_dict(), PATH / "models" / f"best_model{run_number}_{epoch+1}D.pth")
        torch.save(netG.state_dict(), PATH / "models" / f"best_model{run_number}_{epoch+1}G.pth")

     # Plot the losses after training is done
    plt.figure(figsize=(10,5))
    plt.title("Loss")
    plt.plot(mean_G_losses, label="Generator")
    plt.plot(mean_D_losses, label="Disciminator")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()

    plt.xticks([i*len(mean_G_losses)//n_epochs for i in range(n_epochs+1)],[i+1 for i in range(n_epochs+1)])
    
    plt.savefig(PATH / "loss_plots" / f"loss_plot{run_number}.png")
    # plt.show()

def plot():
    netG.load_state_dict(torch.load(PATH / "models" / "best_model5G.pth"))
    with torch.no_grad():
        single_noise = viz_noise[0].unsqueeze(0).to(next(netG.parameters()).device)  # take the first noise vector
        fake_img = netG(single_noise).detach().cpu()

# Convert tensor to numpy image
    img = fake_img.squeeze(0)  # remove batch dimension: (1, C, H, W) -> (C, H, W)
    img = np.transpose(img, (1, 2, 0))  # (C, H, W) -> (H, W, C)
    img = (img - img.min()) / (img.max() - img.min())  # normalize to [0,1] for display

# Plot
    plt.figure(figsize=(4,4))
    plt.axis("off")
    plt.imshow(img)
    plt.show()
    # plt.savefig(PATH / "images" / f"single_image_run{run_number}_epoch{epoch+1}.png")
    plt.close()

if __name__=='__main__':
    # plot()
    train()
    # Example tensor simulating a batch of images
    # test_input = torch.randn(128, 1, 64, 64, device=device)  # Adjust the size as per your input dimensions

    # # Testing the first layer of the discriminator
    # # test_output=F.leaky_relu(netD.conv1(test_input),0.2,inplace=True)
    # # test_output=F.leaky_relu(netD.bn1(netD.conv2(test_output)),0.2,inplace=True)
    # # test_output=F.leaky_relu(netD.bn2(netD.conv3(test_output)),0.2,inplace=True)
    # # test_output=F.leaky_relu(netD.bn3(netD.conv4(test_output)),0.2,inplace=True)
    # # test_output=torch.sigmoid(netD.conv5(test_output))
    # test_output=netD(dataloader[0])
    # print("Test output shape:", test_output.shape)

           