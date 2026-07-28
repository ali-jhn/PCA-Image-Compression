import os
import numpy as np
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

def pca_from_patches(X):
    d, N = X.shape
    mu = np.mean(X, axis=1)
    Xc = X - mu[:, None]
    C = (Xc @ Xc.T) / N
    vals, vecs = np.linalg.eigh(C)
    idx = np.argsort(vals)[::-1]
    return mu, vals[idx], vecs[:, idx]

def main():
    img_path = "../inputs/p6/donald.png"
    out_dir = "outputs_q6"
    os.makedirs(out_dir, exist_ok=True)

    img = Image.open(img_path).convert("L")
    arr = np.array(img, dtype=np.float64)

    X, meta = patch_extract(arr, patch_size=8)
    mu, vals, vecs = pca_from_patches(X)

    Ks = [2, 5, 10, 20]
    d, N = X.shape

    # Original size (bytes) if stored as uint8 image (cropped)
    orig_bytes = meta["H"] * meta["W"]  # 1 byte per pixel

    print("Compression (donald.png grayscale)")
    print(f"Original cropped size: {meta['H']}x{meta['W']} => {orig_bytes} bytes (uint8)")

    Xc = X - mu[:, None]

    for K in Ks:
        Uk = vecs[:, :K]           # (d,K)
        Y = Uk.T @ Xc              # (K,N) coefficients

        # store float32 to reduce file size
        mean32 = mu.astype(np.float32)
        Uk32 = Uk.astype(np.float32)
        Y32 = Y.astype(np.float32)

        out_path = os.path.join(out_dir, f"donald_compressed_K{K}.npz")
        np.savez(out_path, mean=mean32, Uk=Uk32, Y=Y32, meta=meta)

        # approximate bytes (float32 => 4 bytes)
        comp_bytes = (mean32.size + Uk32.size + Y32.size) * 4
        ratio = orig_bytes / comp_bytes if comp_bytes > 0 else 0

        print(f"K={K:2d}: saved {out_path}")
        print(f"      approx compressed bytes={comp_bytes:,}  compression ratio ~ {ratio:.3f}x")

    print("\nNote: این ratio خام است و سربار فایل/متادیتا را حساب نکرده.")
    print("در عمل می‌شود با quantization یا entropy coding حجم را خیلی کمتر کرد.")

if __name__ == "__main__":
    main()
