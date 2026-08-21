"""Fetch the datasets used by the scripts in src/.

Usage:
    python download_data.py            # MNIST + CIFAR-10 + CIFAR-100 via torchvision
    python download_data.py --all      # also print instructions for CelebA and the
                                       # Kaggle MNIST csv used by src/mlp/mnist_numpy.py

Everything is written under DATA_DIR (default ./data), the same directory the
training scripts read from. Set the DATA_DIR environment variable to put the
data somewhere else.
"""
import os
import sys
from pathlib import Path

import torchvision

DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))


def fetch_torchvision():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    root = str(DATA_DIR)
    print(f"Downloading MNIST, CIFAR-10 and CIFAR-100 into {DATA_DIR.resolve()} ...")
    torchvision.datasets.MNIST(root=root, train=True, download=True)
    torchvision.datasets.MNIST(root=root, train=False, download=True)
    torchvision.datasets.CIFAR10(root=root, train=True, download=True)
    torchvision.datasets.CIFAR10(root=root, train=False, download=True)
    torchvision.datasets.CIFAR100(root=root, train=True, download=True)
    torchvision.datasets.CIFAR100(root=root, train=False, download=True)
    print("Done.")


MANUAL = f"""
Two inputs cannot be fetched automatically:

1. MNIST as CSV  -- used by src/mlp/mnist_numpy.py
   The NumPy script reads the Kaggle "Digit Recognizer" train.csv
   (42 000 rows: label + 784 pixel columns).
     https://www.kaggle.com/competitions/digit-recognizer/data
   Put it at:  {DATA_DIR / 'mnist' / 'train.csv'}

2. CelebA  -- used by src/gan/celeba.py
   torchvision.datasets.CelebA(download=True) is unreliable because the files
   are hosted on Google Drive with a daily quota. Download them by hand from
     https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html
   (img_align_celeba.zip plus the list_*.txt / identity_CelebA.txt files) and
   unpack them so that the layout is:
     {DATA_DIR / 'celeba' / 'img_align_celeba' / '000001.jpg'}
     {DATA_DIR / 'celeba' / 'list_attr_celeba.txt'}
     {DATA_DIR / 'celeba' / 'list_eval_partition.txt'}
     ... (the other list files alongside)
   The script then loads it with torchvision.datasets.CelebA(root=DATA_DIR).
"""


if __name__ == "__main__":
    if "--manual-only" not in sys.argv:
        fetch_torchvision()
    print(MANUAL)
