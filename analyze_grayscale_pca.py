import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

def patch_extract(img_gray: np.ndarray, patch_size: int = 8):
    H, W = img_gray.shape
    ps = patch_size
    Hc = (H // ps) * ps
    Wc = (W // ps) * ps
    img_gray = img_gray[:Hc, :Wc]
    H, W = img_gray.shape

    nbh = H // ps
    nbw = W // ps
    N = nbh * nbw
    X = np.zeros((ps*ps, N), dtype=np.float64)

    col = 0
    for i in range(nbh):
        for j in range(nbw):
            block = img_gray[i*ps:(i+1)*ps, j*ps:(j+1)*ps]
            X[:, col] = block.reshape(-1)
            col += 1

    meta = {"H": H, "W": W, "patch_size": ps, "nbh": nbh, "nbw": nbw, "num_patches": N}
    return X, meta

def normalize_for_show(x2d):
    x = x2d.astype(np.float64)
    mn, mx = x.min(), x.max()
    if mx - mn < 1e-12:
        return np.zeros_like(x)
    return (x - mn) / (mx - mn)

def pca_from_patches(X):
    d, N = X.shape
    mu = np.mean(X, axis=1)             # (d,)
    Xc = X - mu[:, None]                # (d,N)

    # covariance (d,d)
    C = (Xc @ Xc.T) / N

    # eigendecomposition (symmetric)
    vals, vecs = np.linalg.eigh(C)      # ascending
    idx = np.argsort(vals)[::-1]        # descending
    vals = vals[idx]
    vecs = vecs[:, idx]
    return mu, vals, vecs

def main():
    img_path = "../inputs/p6/donald.png"
    out_dir = "outputs_q6"
    os.makedirs(out_dir, exist_ok=True)

    img = Image.open(img_path).convert("L")
    arr = np.array(img, dtype=np.float64)

    X, meta = patch_extract(arr, patch_size=8)
    mu, vals, vecs = pca_from_patches(X)

    print(" PCA on patches donald.png ")
    print(f"X shape: {X.shape}  (d=64, N={X.shape[1]})")
    print("Top 20 eigenvalues:")
    for i in range(20):
        print(f"{i+1:2d}: {vals[i]:.6e}")

    # Save PCA results
    np.savez(os.path.join(out_dir, "donald_pca.npz"),
             mean=mu.astype(np.float32),
             eigvals=vals.astype(np.float32),
             eigvecs=vecs.astype(np.float32),
             meta=meta)

    # Plot mean patch
    mean_patch = mu.reshape(8, 8)
    plt.figure(figsize=(3, 3))
    plt.imshow(mean_patch, cmap="gray")
    plt.title("Mean 8x8 Patch")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "p6b_mean_patch.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(8, 4))
    for i in range(8):
        eig_img = vecs[:, i].reshape(8, 8)
        plt.subplot(2, 4, i+1)
        plt.imshow(normalize_for_show(eig_img), cmap="gray")
        plt.title(f"eig {i+1}")
        plt.axis("off")
    plt.suptitle("Top-8 Eigenimages (8x8)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "p6b_top8_eigenimages.png"), dpi=200)
    plt.close()

    print(f"Saved PCA: {out_dir}/donald_pca.npz")
    print(f"Saved plots: {out_dir}/p6b_mean_patch.png , {out_dir}/p6b_top8_eigenimages.png")

if __name__ == "__main__":
    main()
