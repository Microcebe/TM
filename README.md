# Des mathématiques aux machines "pensantes": voyage au coeur des réseaux de neurones artificiels

This repository contains the complete thesis paper for my *Travail de Maturité*, which was awarded the distinction (**"Très Bien"**) at the 59th Science et jeunesse National Contest.

## Abstract
Ce travail explore les différentes facettes des réseaux neuronaux, par une
approche mathématique puis expérimentale. D’abord, nous établissons les
fondements mathématiques nécessaires à la compréhension des réseaux en
présentant notamment des notions d’algèbre linéaire et de calcul différentiel.
Ensuite, la partie expérimentale est divisée en trois catégories de modèles :
les Multilayer Perceptron (MLP), les Convolutional Neural Network (CNN) et
les Generative Adversarial Network (GAN). Les modèles sont présentés théoriquement puis entraînés et évalués sur des bases de données telles que MNIST,
CIFAR ou CELEB-A. Lors de cette phase pratique, plusieurs techniques sont appliquées pour améliorer les performances des réseaux neuronaux.

## Recognition
* **Award:** Mention "Très Bien" - 59ème Concours National (Zürich, 2025)
* **Expert Commendation:** "Dans un contexte où l’intelligence artificielle est de plus en plus utilisée comme un processus automatisé et invisible, Monsieur Stragiotti a su mettre en lumière les principes fondamentaux du deep learning, en articulant les concepts mathématiques sous-jacents, leurs applications concrètes et leurs implémentations. Son approche intégrative fait de ce travail un support didactique complet. En effet, son travail témoigne d’une maîtrise remarquable de la synthèse entre mathématiques et programmation, ainsi que d’un intérêt profond à rendre ces connaissances accessibles et compréhensibles." *Dr. Sandrine Tornay*

## Model Architectures Detailed in the Paper
1. **Multi-Layer Perceptron (MLP):** MNIST database
2. **Convolutional Neural Network (CNN):** CIFAR-10 and CIFAR-100 databases
3. **Generative Adversarial Network (GAN):** MNIST and CELEB-A databases

---

## Repository map

```
TM/
├── paper/                  the thesis (PDF, French) and the contest certificate
├── src/
│   ├── mlp/
│   │   ├── mnist_numpy.py      MLP written from scratch in NumPy – forward pass,
│   │   │                       backpropagation and gradient descent by hand (§2.6 of the thesis)
│   │   └── mnist_pytorch.py    the same experiment in PyTorch (architectures 1 and 2, §3.1)
│   ├── cnn/
│   │   ├── cifar10.py          CNNs on CIFAR-10 – Convnet (arch. 1), Convnet2 (arch. 2), SimplerConvNet (§3.2.2)
│   │   └── cifar100.py         transfer learning CIFAR-10 → CIFAR-100 (§3.2.3)
│   └── gan/
│       ├── mnist.py            DCGAN on MNIST (§3.4.2)
│       ├── cifar10.py          DCGAN on CIFAR-10 (intermediate experiment, not in the thesis)
│       └── celeba.py           DCGAN on CelebA, latent dimension 128 (§3.4.3)
├── checkpoints/            four trained weights, ready to load (Git LFS, ~46 MB total)
├── figures/                training curves and architecture diagrams used in the thesis
├── download_data.py        fetches MNIST / CIFAR-10 / CIFAR-100, prints instructions for CelebA
├── requirements.txt
└── LICENSE                 MIT
```

The scripts are published as they were when the thesis was written. Apart from
replacing hard-coded Windows paths with `DATA_DIR` / `RESULTS_DIR`, their
contents are unchanged, so they read like a lab notebook: earlier architectures
and discarded experiments are left in as comments, and the run numbers in each
file point at the TensorBoard logs the thesis figures were taken from.

## Running the code

```bash
pip install -r requirements.txt
python download_data.py          # MNIST, CIFAR-10, CIFAR-100 → ./data
python src/cnn/cifar10.py        # trains, logs to ./results/cifar10/run_28
tensorboard --logdir results
```

* `DATA_DIR` (default `./data`) and `RESULTS_DIR` (default `./results`) can be
  overridden with environment variables.
* Each training script writes TensorBoard scalars, the model graph and a
  hyper-parameter card to `RESULTS_DIR/<experiment>/run_<n>/`, and saves
  `best_model.pth` there at the end of every epoch.
* `src/mlp/mnist_numpy.py` needs the Kaggle *Digit Recognizer* `train.csv`
  (see `download_data.py`). As saved, it loads previously trained parameters
  and opens a small drawing pad (Windows only, needs `pywin32`); uncomment the
  `gradient_descent(...)` call at the `TRAIN` marker to train from scratch.
* `src/gan/celeba.py` expects CelebA under `DATA_DIR/celeba/`; the download is
  manual (Google Drive quota), instructions are printed by `download_data.py`.
* CUDA is used when available; the CelebA GAN is slow on CPU.

## Checkpoints

| File | Loads into | Trained by | Source run |
|---|---|---|---|
| `checkpoints/mnist_mlp.pth` | `NN` in `src/mlp/mnist_pytorch.py` (784 → 500 → 10) | `mnist_pytorch.py` | architecture 2 |
| `checkpoints/cifar10_cnn.pth` | `Convnet2` in `src/cnn/cifar10.py` | `cifar10.py` | run 26 (87.1 % validation) |
| `checkpoints/mnist_dcgan_generator.pth` | `Generator` in `src/gan/mnist.py` | `gan/mnist.py` | – |
| `checkpoints/celeba_dcgan_generator.pth` | `Generator` in `src/gan/celeba.py` | `gan/celeba.py` | run 8, epoch 9 |

```python
import torch
from src.cnn.cifar10 import Convnet2      # or copy the class definition
model = Convnet2()
model.load_state_dict(torch.load("checkpoints/cifar10_cnn.pth", map_location="cpu"))
model.eval()
```

(Importing a script runs its training loop; for inference copy the class you
need into your own file, or load the checkpoint into the class by hand as above.)

## Results

Accuracies as reported in the thesis, with the corresponding value read from
the TensorBoard log of the run the figure was made from. Validation = the
10 000-image test split of each dataset.

| Experiment | Model | Thesis | TensorBoard (validation) | Run |
|---|---|---|---|---|
| MNIST, MLP architecture 1 (784-10-10-10), 10 epochs, lr 0.001 | `mnist_pytorch.py` | 90 % reached | 91.8 % | run 9 |
| MNIST, architecture 1, lr 0.002 | | ≈ 93 % | 92.9 % | run 10 |
| MNIST, architecture 1, continued from run 9 (+10 epochs) | | +3 % | 93.2 % | run 11 |
| MNIST, MLP architecture 2 (784-500-10), 10 epochs | | see fig. 3.7 | 97.6 % | run 12 |
| MNIST, architecture 2, 50 epochs | | – | 98.2 % | run 13 |
| CIFAR-10, Convnet (arch. 1), 10 epochs, no augmentation | `cifar10.py` | 70.3 % | 68.1 % – 71.6 % | runs 1, 3, 4 |
| CIFAR-10, Convnet2 (arch. 2: batch-norm, dropout, augmentation), 100 epochs | | **87.5 %** | **87.1 %** | run 25 → 26 |
| CIFAR-10, SimplerConvNet, augmentation, 90 epochs | | – | 86.3 % | run 23 → 24 → 28 |
| CIFAR-100, transfer from CIFAR-10 run 28, 60 epochs | `cifar100.py` | 73 % ¹ | 63.9 % | run 13 → 14 |
| CIFAR-100, same network from scratch, 80 + 50 epochs | | – | 59.4 % | run 3 → 4 |

¹ The TensorBoard log of run 14 ends at 73.1 % *training* accuracy and 63.9 %
*validation* accuracy; the figure quoted in the thesis appears to be the former.

Arrows (run 23 → 24 → 28) mean a run was resumed from the previous run's
checkpoint; the epoch counts in the thesis are the totals over the chain.

## Ablation history (CIFAR-10)

Everything below comes from the hyper-parameter cards and scalar logs written
by `cifar10.py` to TensorBoard (43 runs between March and September 2024).
Batch size 32 and Adam throughout; lr 0.001 unless stated.

| Run(s) | Change | Epochs | Validation acc. | Training acc. | Outcome |
|---|---|---|---|---|---|
| 1 | Convnet (arch. 1), baseline | 10 | 68.1 % | 70.0 % | |
| 2 | baseline, longer | 30 | 70.6 % | 83.2 % | training ≫ validation: overfitting |
| 5, 6 | + data augmentation (flip, rotation, affine, colour jitter) | 10 | 72.3 %, 74.1 % | 85.7 %, 71.3 % | gap closes |
| 7, 8 | + data augmentation, longer | 20, 50 | 76.8 %, 78.5 % | 75.2 %, 78.0 % | no more overfitting, slow gains |
| 19, 20 | + dropout 0.5 (no augmentation) | 10 | 72.6 %, 76.3 % | 85.7 %, 74.5 % | |
| `trainingtest3withweightdecay` | + weight decay 1e-4 | – | – ² | – ² | "didn't work" (comment in the script) |
| `trainingtest4dataaugmentation_scheduler` | + StepLR scheduler | – | – ² | – ² | "didn't work" |
| 22 | augmentation, lr 0.002 | 10 | 73.8 % | 82.1 % | |
| 9 | **Convnet2** (6 conv + batch-norm + global avg-pool + dropout), no augmentation | 10 | 71.1 % | 68.9 % | |
| 10, 11 | Convnet2 + augmentation | 20, 50 | 81.1 %, 85.3 % | 74.7 %, 82.9 % | |
| 12 | Convnet2 + augmentation, lr 0.003 | 10 | 83.9 % | 80.7 % | |
| 13 | Convnet2 + augmentation, lr 0.01 | 10 | 54.2 % | 42.1 % | lr too high |
| 15, 16 | Convnet2, no augmentation | 10, 20 | 68.0 %, 81.0 % | 68.1 %, 92.4 % | overfits without augmentation |
| 25 → 26 | Convnet2 + augmentation, 50 + 50 epochs | 100 | 80.3 % → **87.1 %** | 78.6 % → 92.2 % | best model; `checkpoints/cifar10_cnn.pth` |
| 27 | Convnet2 + augmentation, single run | 100 | 83.6 % | 85.2 % | |
| 23 → 24 → 28 | **SimplerConvNet** (3 conv + batch-norm + global avg-pool) + augmentation | 20 + 50 + 20 | 73.1 % → 84.2 % → 86.3 % | 70.1 % → 83.7 % → 87.5 % | final model in the script |

² These early experiments were logged as PNG curves only, before TensorBoard
was set up; no scalar values are available.

CIFAR-100 (`cifar100.py`): training the CIFAR-10 network from scratch reaches
43.5 % after 80 epochs and 59.4 % after 50 more (runs 3 → 4); starting from the
CIFAR-10 weights of run 28 with a new 100-way output layer gives 51.9 % after
20 epochs (runs 7, 8), 57.5 % after 40 epochs at lr 0.005 (run 13) and
63.9 % after 20 further epochs at lr 0.002 (run 14).

## Training curves

Exported from TensorBoard for the thesis (`figures/`); each chart shows the
training and the validation curve.

| | Accuracy | Loss |
|---|---|---|
| MNIST arch. 1, 10 epochs (run 9) | ![](figures/mnist_mlp/accuracy_run9.svg) | ![](figures/mnist_mlp/loss_run9.svg) |
| MNIST arch. 2, 10 epochs (run 12) | ![](figures/mnist_mlp/accuracy_run12.svg) | ![](figures/mnist_mlp/loss_run12.svg) |
| CIFAR-10 Convnet, no augmentation (run 4) | ![](figures/cifar10/accuracy_run4.svg) | ![](figures/cifar10/loss_run4.svg) |
| CIFAR-10 Convnet + augmentation (run 6) | ![](figures/cifar10/accuracy_run6.svg) | ![](figures/cifar10/loss_run6.svg) |
| CIFAR-10 SimplerConvNet, last 20 of 90 epochs (run 28) | ![](figures/cifar10/accuracy_run28.svg) | ![](figures/cifar10/loss_run28.svg) |

Data augmentation as applied to the CIFAR-10 training set:

![](figures/cifar10/data_augmentation_examples.png)

### GAN samples

| MNIST DCGAN, epoch 1 → epoch 20 (run 5) | CelebA DCGAN, epoch 1 → epoch 9 (run 8) |
|---|---|
| ![](figures/gan/mnist_run5_epoch0.png) ![](figures/gan/mnist_run5_epoch19.png) | ![](figures/gan/celeba_run8_epoch1.png) ![](figures/gan/celeba_run8_epoch9.png) |

Architecture diagrams (LeNet style, as in the thesis): `figures/architectures/`.

## Known limitations of the code

These are documented rather than fixed so that the published scripts stay
identical to the ones that produced the thesis results.

* In the three classifier scripts the running totals used for accuracy are not
  reset between epochs, so the logged *training* and *validation* accuracies
  are cumulative averages over the run so far. They lag the true per-epoch
  accuracy while the model is still improving; the figures above are therefore
  slightly conservative.
* `best_model.pth` is written at the end of every epoch, not only when
  validation improves.
* In `src/mlp/mnist_numpy.py` the bias gradients `db1`, `db2` are summed over
  all elements (a scalar per layer) instead of per neuron; the network trains
  regardless, but it is a simplification of the equations derived in §2.6.
* No random seeds are set, so reruns will not reproduce the curves exactly.

## Datasets

| Dataset | Used by | How to get it |
|---|---|---|
| MNIST | `mlp/mnist_pytorch.py`, `gan/mnist.py` | `download_data.py` (torchvision) |
| MNIST as CSV (Kaggle *Digit Recognizer*) | `mlp/mnist_numpy.py` | manual, see `download_data.py` |
| CIFAR-10 | `cnn/cifar10.py`, `gan/cifar10.py` | `download_data.py` |
| CIFAR-100 | `cnn/cifar100.py` | `download_data.py` |
| CelebA (aligned & cropped) | `gan/celeba.py` | manual, see `download_data.py` |

## Acknowledgements

The DCGAN training loops follow the structure of the official PyTorch DCGAN
tutorial; the architectures, experiments and the mathematical treatment in the
thesis are my own. Expert evaluation of the thesis by Dr. Sandrine Tornay.

## Licence

Code and figures: MIT (see `LICENSE`). The thesis PDF in `paper/` is
© Sébastien Stragiotti, all rights reserved.
