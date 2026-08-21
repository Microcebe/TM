import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim as optim
import torch.utils.data 
import torchvision.transforms as transforms
import torchvision.datasets as dset
import torchvision.utils as vutils
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter  # Import TensorBoard
import os
from pathlib import Path

# Configurable locations (defaults are relative to the current working directory)
DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", "./results"))
# Hyperparameters and other configurations
DATA_PATH = DATA_DIR
PATH = RESULTS_DIR / "gan_mnist"
BATCH_SIZE = 128
IMAGE_CHANNEL = 1
Z_DIM = 100
G_HIDDEN = 64
X_DIM = 64
D_HIDDEN = 64
EPOCH_NUM = 20
REAL_LABEL = 1
FAKE_LABEL = 0
lr = 2e-4
seed = 1
run_number = 5


device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data preprocessing
dataset = dset.MNIST(root=str(DATA_PATH), download=True,
                     transform=transforms.Compose([
                     transforms.Resize(X_DIM),
                     transforms.ToTensor(),
                     transforms.Normalize((0.5,), (0.5,))
                     ]))

# Dataloader
dataloader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE,
                                         shuffle=True, num_workers=2)

# Initialize the TensorBoard writer
os.makedirs(PATH / "models" / f"run_{run_number}", exist_ok=True)
os.makedirs(PATH / "images" / f"run_{run_number}", exist_ok=True)
writer = SummaryWriter(str(PATH / "runs" / f"run_{run_number}"))

class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()
        self.main = nn.Sequential(
            # input layer
            nn.ConvTranspose2d(Z_DIM, G_HIDDEN * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(G_HIDDEN * 8),
            nn.ReLU(True),
            # 1st hidden layer
            nn.ConvTranspose2d(G_HIDDEN * 8, G_HIDDEN * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(G_HIDDEN * 4),
            nn.ReLU(True),
            # 2nd hidden layer
            nn.ConvTranspose2d(G_HIDDEN * 4, G_HIDDEN * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(G_HIDDEN * 2),
            nn.ReLU(True),
            # 3rd hidden layer
            nn.ConvTranspose2d(G_HIDDEN * 2, G_HIDDEN, 4, 2, 1, bias=False),
            nn.BatchNorm2d(G_HIDDEN),
            nn.ReLU(True),
            # output layer
            nn.ConvTranspose2d(G_HIDDEN, IMAGE_CHANNEL, 4, 2, 1, bias=False),
            nn.Tanh()
        )

    def forward(self, input):
        return self.main(input)
    
class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.main = nn.Sequential(
            # 1st layer
            nn.Conv2d(IMAGE_CHANNEL, D_HIDDEN, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # 2nd layer
            nn.Conv2d(D_HIDDEN, D_HIDDEN * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(D_HIDDEN * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # 3rd layer
            nn.Conv2d(D_HIDDEN * 2, D_HIDDEN * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(D_HIDDEN * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # 4th layer
            nn.Conv2d(D_HIDDEN * 4, D_HIDDEN * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(D_HIDDEN * 8),
            nn.LeakyReLU(0.2, inplace=True),
            # output layer
            nn.Conv2d(D_HIDDEN * 8, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, input):
        return self.main(input).view(-1, 1).squeeze(1)

# Create the generator
netG = Generator().to(device)

# Create the discriminator
netD = Discriminator().to(device)

# Initialize BCELoss function
criterion = nn.BCELoss()

# Create batch of latent vectors that I will use to visualize the progression of the generator
viz_noise = torch.randn(BATCH_SIZE, Z_DIM, 1, 1, device=device)

# Setup Adam optimizers for both G and D
optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(0.5, 0.999))
optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(0.5, 0.999))

img_list = []
G_losses = []
D_losses = []
iters = 0
#training loop 1
# def train():
#     for epoch in range(EPOCH_NUM):
#         for i, data in enumerate(dataloader, 0):
#             
#             netG.zero_grad()
#             noise = torch.randn(BATCH_SIZE, Z_DIM, 1, 1, 
#             device=device)  
#             fake_images = netG(noise) 

#          
#             real_images = data[0].to(device) 
#             b_size = real_images.size(0) 
#             label_real = torch.full((b_size,), 1, 
#             dtype=torch.float, device=device)  
#             label_fake = torch.full((b_size,), 0, 
#             dtype=torch.float, device=device)
            
#            
#             output_real = netD(real_images).view(-1)
            
#            
#             output_fake = netD(fake_images.detach()).view(-1)
            
#            
#             errD_fake = criterion(output_fake, label_fake) 
#             errD_real = criterion(output_real, label_real)
#             errD = errD_real + errD_fake  # Somme des pertes 
#             # réelles et fausses

#            
#             netD.zero_grad()  
#             errD.backward()
#             optimizerD.step()

#      
#             errG = criterion(output_fake, label_real)
            
#   
#             netG.zero_grad()  
#             errG.backward()  
#             optimizerG.step() 


# Training Loop 2
def train():
    print("Starting Training Loop...")
    iters = 0
    for epoch in range(EPOCH_NUM):
        for i, data in enumerate(dataloader, 0):

            # (1) Update the discriminator with real data
            netD.zero_grad()
            real_cpu = data[0].to(device)
            b_size = real_cpu.size(0)
            label = torch.full((b_size,), REAL_LABEL, dtype=torch.float, device=device)
            output = netD(real_cpu).view(-1)
            errD_real = criterion(output, label)
            errD_real.backward()
            D_x = output.mean().item()

            # (2) Update the discriminator with fake data
            noise = torch.randn(b_size, Z_DIM, 1, 1, device=device)
            fake = netG(noise)
            label.fill_(FAKE_LABEL)
            output = netD(fake.detach()).view(-1)
            errD_fake = criterion(output, label)
            errD_fake.backward()
            D_G_z1 = output.mean().item()
            errD = errD_real + errD_fake
            optimizerD.step()

            # (3) Update the generator with fake data
            netG.zero_grad()
            label.fill_(REAL_LABEL)
            output = netD(fake).view(-1)
            errG = criterion(output, label)
            errG.backward()
            D_G_z2 = output.mean().item()
            optimizerG.step()

            # Log the losses to TensorBoard
            writer.add_scalar('Loss Discriminator', errD.item(), iters)
            writer.add_scalar('Loss Generator', errG.item(), iters)

            # Output training stats
            if i % 50 == 0:
                print('[%d/%d][%d/%d]\tLoss_D: %.4f\tLoss_G: %.4f\tD(x): %.4f\tD(G(z)): %.4f / %.4f'
                    % (epoch, EPOCH_NUM, i, len(dataloader),
                        errD.item(), errG.item(), D_x, D_G_z1, D_G_z2))

            iters += 1
        
        torch.save(netG.state_dict(), PATH / "models" / f"run_{run_number}" / f"best_generator{epoch}.pth")
        
        with torch.no_grad():
            fake_images = netG(viz_noise).detach().cpu()  # Use the same viz_noise for consistency
        img_grid = vutils.make_grid(fake_images[:15], nrow=5, padding=2, normalize=True)

        # Plot the images
        plt.figure(figsize=(8, 8))
        plt.axis("off")
        plt.imshow(np.transpose(img_grid, (1, 2, 0)))
        plt.savefig(PATH / "images" / f"run_{run_number}" / f"epoch_{epoch}")  # Save the plot
        plt.close()

    # Close the TensorBoard writer
    writer.close()

if __name__=='__main__':
    train()

