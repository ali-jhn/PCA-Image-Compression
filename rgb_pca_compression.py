import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

def patch_extract_rgb(img_rgb: np.ndarray, patch_size: int = 8):
    assert img_rgb.ndim == 3 and img_rgb.shape[2] == 3, "Input must be RGB (H,W,3)"
    H, W, _ = img_rgb.shape
    ps = patch_size
    Hc = (H // ps) * ps
    Wc = (W // ps) * ps
    img_rgb = img_rgb[:Hc, :Wc, :]
    H, W, _ = img_rgb.shape

    nbh = H // ps
    nbw = W // ps
    N = nbh * nbw
    d = ps * ps * 3
    X = np.zeros((d, N), dtype=np.float64)

    col = 0
    for i in range(nbh):
        for j in range(nbw):
            block = img_rgb[i*ps:(i+1)*ps, j*ps:(j+1)*ps, :]   # (ps,ps,3)
            X[:, col] = block.reshape(-1)  # length 192
            col += 1

    meta = {"H": H, "W": W, "patch_size": ps, "nbh": nbh, "nbw": nbw, "num_patches": N}
    return X, meta

def patch_reconstruct_rgb(Xhat: np.ndarray, meta: dict):
    ps = meta["patch_size"]
    H, W = meta["H"], meta["W"]
    nbh, nbw = meta["nbh"], meta["nbw"]
    img_rec = np.zeros((H, W, 3), dtype=np.float64)

    col = 0
    for i in range(nbh):
        for j in range(nbw):
            block = Xhat[:, col].reshape(ps, ps, 3)
            img_rec[i*ps:(i+1)*ps, j*ps:(j+1)*ps, :] = block
            col += 1
    return img_rec

def pca_from_patches(X):
    d, N = X.shape
    mu = np.mean(X, axis=1)
    Xc = X - mu[:, None]
    C = (Xc @ Xc.T) / N
    vals, vecs = np.linalg.eigh(C)
    idx = np.argsort(vals)[::-1]
    return mu, vals[idx], vecs[:, idx]

def reconstruct_patches(mean, Uk, Y):
    return mean[:, None] + Uk @ Y

def normalize_for_show(img):
    img = img.astype(np.float64)
    mn, mx = img.min(), img.max()
    if mx - mn < 1e-12:
        return np.zeros_like(img)
    return (img - mn) / (mx - mn)

def psnr_rgb(orig, rec, max_val=255.0):
    orig = orig.astype(np.float64)
    rec = rec.astype(np.float64)
    mse = np.mean((orig - rec) ** 2)
    if mse < 1e-12:
        return 99.0
    return 10.0 * np.log10((max_val ** 2) / mse)

def main():
    img_path = "../inputs/p6/joe.png"
    out_dir = "outputs_q6"
    os.makedirs(out_dir, exist_ok=True)

    img = Image.open(img_path).convert("RGB")
    arr = np.array(img, dtype=np.float64)

    X, meta = patch_extract_rgb(arr, patch_size=8)
    mu, vals, vecs = pca_from_patches(X)

    print("PCA Compression for Color Image (joe.png)")
    print(f"X shape: {X.shape} (d=192, N={X.shape[1]})")
    print("Top 20 eigenvalues:")
    for i in range(20):
        print(f"{i+1:2d}: {vals[i]:.6e}")

    # save PCA
    np.savez(os.path.join(out_dir, "joe_pca.npz"),
             mean=mu.astype(np.float32),
             eigvals=vals.astype(np.float32),
             eigvecs=vecs.astype(np.float32),
             meta=meta)

    # mean patch visualization (8x8x3)
    mean_patch = mu.reshape(8, 8, 3)
    plt.figure(figsize=(3, 3))
    plt.imshow(np.clip(mean_patch, 0, 255).astype(np.uint8))
    plt.title("Mean RGB Patch (8x8)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "p6f_mean_patch_rgb.png"), dpi=200)
    plt.close()

    # top-8 eigenimages visualization (reshape 8x8x3 then normalize)
    plt.figure(figsize=(8, 4))
    for i in range(8):
        eig_img = vecs[:, i].reshape(8, 8, 3)
        plt.subplot(2, 4, i+1)
        plt.imshow(normalize_for_show(eig_img))
        plt.title(f"eig {i+1}")
        plt.axis("off")
    plt.suptitle("Top-8 Eigenimages (RGB patches)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "p6f_top8_eigenimages_rgb.png"), dpi=200)
    plt.close()

    # compression + reconstruction
    Ks = [2, 5, 10, 20]
    Xc = X - mu[:, None]
    orig_cropped = arr[:meta["H"], :meta["W"], :]

    for K in Ks:
        Uk = vecs[:, :K]
        Y = Uk.T @ Xc

        # reconstruct patches & image
        Xhat = reconstruct_patches(mu, Uk, Y)
        img_rec = patch_reconstruct_rgb(Xhat, meta)
        img_rec_u8 = np.clip(img_rec, 0, 255).astype(np.uint8)

        p = psnr_rgb(orig_cropped, img_rec, max_val=255.0)
        print(f"K={K:2d}: PSNR={p:.2f} dB")

        Image.fromarray(img_rec_u8).save(os.path.join(out_dir, f"joe_reconstructed_K{K}.png"))

        # side-by-side
        plt.figure(figsize=(8, 4))
        plt.subplot(1, 2, 1)
        plt.imshow(np.clip(orig_cropped, 0, 255).astype(np.uint8))
        plt.title("Original (cropped)")
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.imshow(img_rec_u8)
        plt.title(f"Reconstructed (K={K})\nPSNR={p:.2f} dB")
        plt.axis("off")

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"p6f_compare_K{K}.png"), dpi=200)
        plt.close()

    print("\nنکته‌ی مهم برای رنگی:")
    print("- چون d=192 است، برای کیفیت مشابه معمولاً K بزرگ‌تری نسبت به grayscale لازم می‌شود.")
    print("- PCA روی بردار RGB باعث می‌شود همبستگی بین کانال‌ها هم یاد گرفته شود.")

if __name__ == "__main__":
    main()
