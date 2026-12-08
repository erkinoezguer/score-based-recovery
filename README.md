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

Add citations and attribution for any externally adapted model architecture, training routines or sampling code before publication.
