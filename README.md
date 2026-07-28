# PCA Image Compression from Scratch

A from-scratch implementation of patch-based image compression using Principal Component Analysis (PCA). The project processes both grayscale and RGB images, projects non-overlapping image patches onto a lower-dimensional PCA basis, and reconstructs the images using different numbers of principal components.

## Overview

Each input image is divided into non-overlapping `8 × 8` patches. Grayscale patches are represented as 64-dimensional vectors, while RGB patches are represented as 192-dimensional vectors. PCA is then computed from the patch covariance matrix using NumPy eigendecomposition.

The compressed representation keeps only the first `K` principal components, with experiments performed for:

```text
K = 2, 5, 10, 20
```

Reconstruction quality is evaluated using Mean Squared Error (MSE) and Peak Signal-to-Noise Ratio (PSNR).

## Features

- Non-overlapping patch extraction
- PCA implementation using NumPy
- Mean patch and eigenpatch visualization
- Low-dimensional patch encoding
- Grayscale and RGB image reconstruction
- MSE and PSNR evaluation
- Visual comparison across multiple values of `K`

## Project Structure

```text
.
├── input_images/
│   ├── grayscale_input.png
│   └── rgb_input.png
├── results/
│   ├── grayscale_mean_patch.png
│   ├── grayscale_top8_eigenpatches.png
│   ├── grayscale_comparison_k2.png
│   ├── grayscale_comparison_k5.png
│   ├── grayscale_comparison_k10.png
│   ├── grayscale_comparison_k20.png
│   ├── rgb_mean_patch.png
│   ├── rgb_top8_eigenpatches.png
│   ├── rgb_comparison_k2.png
│   ├── rgb_comparison_k5.png
│   ├── rgb_comparison_k10.png
│   └── rgb_comparison_k20.png
├── extract_grayscale_patches.py
├── analyze_grayscale_pca.py
├── compress_grayscale_patches.py
├── reconstruct_grayscale_patches.py
├── reconstruct_grayscale_image.py
├── rgb_pca_compression.py
├── requirements.txt
└── README.md
```

## Method

1. Divide the image into non-overlapping `8 × 8` patches.
2. Flatten each patch into a column vector.
3. Subtract the mean patch from all vectors.
4. Construct the covariance matrix.
5. Compute and sort the eigenvalues and eigenvectors.
6. Project each centered patch onto the first `K` eigenvectors.
7. Reconstruct the patches and merge them into the output image.
8. Compare reconstruction quality for different values of `K`.

## Results

### Grayscale PCA basis

![Top grayscale eigenpatches](results/grayscale_top8_eigenpatches.png)

### Grayscale reconstruction

| K = 2 | K = 20 |
|---|---|
| ![Grayscale reconstruction with K=2](results/grayscale_comparison_k2.png) | ![Grayscale reconstruction with K=20](results/grayscale_comparison_k20.png) |

### RGB PCA basis

![Top RGB eigenpatches](results/rgb_top8_eigenpatches.png)

### RGB reconstruction

| K = 2 | K = 20 |
|---|---|
| ![RGB reconstruction with K=2](results/rgb_comparison_k2.png) | ![RGB reconstruction with K=20](results/rgb_comparison_k20.png) |

### Reconstruction quality

| Components (`K`) | Grayscale PSNR | RGB PSNR |
|---:|---:|---:|
| 2 | 27.73 dB | 25.50 dB |
| 5 | 32.25 dB | 30.21 dB |
| 10 | 35.57 dB | 33.04 dB |
| 20 | 39.53 dB | 36.81 dB |

Increasing `K` preserves more detail and improves PSNR, but also increases the size of the low-dimensional representation. The lowest-dimensional reconstructions are visibly smoother, while larger values of `K` recover sharper edges and finer texture.

## Installation

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

Run the grayscale pipeline in order:

```powershell
python extract_grayscale_patches.py
python analyze_grayscale_pca.py
python compress_grayscale_patches.py
python reconstruct_grayscale_patches.py
python reconstruct_grayscale_image.py
```

Run the RGB pipeline:

```powershell
python rgb_pca_compression.py
```

## Dependencies

- Python 3
- NumPy
- Pillow
- Matplotlib

## Notes

The PCA workflow is implemented directly with NumPy rather than using a ready-made PCA class from a machine-learning library.
