# Score-Based Compressed Sensing on Fashion-MNIST

An exploratory PyTorch implementation of score-based image reconstruction from noisy linear measurements, with Orthogonal Matching Pursuit (OMP) as a baseline.

## Overview

The measurement model is `y = P x + v`, where `x` is a vectorized 28 × 28 Fashion-MNIST image, `P` is a random Gaussian measurement matrix, and `v` is additive Gaussian noise.

The notebook investigates:

- Time-conditioned U-Net score estimation using denoising score matching.
- Image-domain and Haar wavelet-domain sparsity.
- Measurement-guided Langevin reconstruction.
- OMP as a sparse-recovery baseline.
- Reconstruction error versus noise level and number of measurements.

## Run the notebook

1. Open `score_based_compressed_sensing.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type → GPU** (recommended).
3. Run the cells in order. The setup cell installs PyWavelets; training downloads Fashion-MNIST and creates the local model checkpoint.

Dependencies: Python, PyTorch, torchvision, NumPy, Matplotlib, tqdm and PyWavelets. Most are preinstalled in Colab.

## Repository contents

| File | Description |
| --- | --- |
| `score_based_compressed_sensing.ipynb` | Model, training, reconstruction and evaluation |
| `README.md` | Project overview and usage instructions |

## Evaluation and limitations

The notebook reports mean squared error (MSE), not normalized MSE. The experiments use a single test image and a short training run. The posterior sampler uses heuristic likelihood-gradient scaling; the baseline settings and SNR definition require further review before treating the experiments as a controlled benchmark.

Selected visual outputs are retained from the original run for illustration. The reorganized notebook has not been executed end to end.

## References

Masoud Nickparvar. Brain Tumor MRI Dataset. https://www.kaggle.com/datasets/masoudnickparvar/
brain-tumor-mri-dataset. Accessed: April 10, 2025. 2022.

Yang Song. Generative Modeling by Estimating Gradients of the Data Distribution. https://yang-song.net/
blog/2021/score/. Accessed: 2025-04-10. Feb. 2021.

M. Arvinte and J. I. Tamir. “MIMO channel estimation using score-based generative models”. In: IEEE
Transactions on Wireless Communications 22.6 (June 2023), pp. 3698–3713
