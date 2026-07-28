import os
import numpy as np
from PIL import Image

def patch_extract(img_gray: np.ndarray, patch_size: int = 8):

    assert img_gray.ndim == 2, "Input must be grayscale (H,W)"
    H, W = img_gray.shape
    ps = patch_size

    # crop to be divisible 
    Hc = (H // ps) * ps
    Wc = (W // ps) * ps
    if (Hc != H) or (Wc != W):
        img_gray = img_gray[:Hc, :Wc]
        H, W = img_gray.shape

    nbh = H // ps
    nbw = W // ps
    N = nbh * nbw

    X = np.zeros((ps * ps, N), dtype=np.float32)

    col = 0
    for i in range(nbh):
        for j in range(nbw):
            block = img_gray[i*ps:(i+1)*ps, j*ps:(j+1)*ps]
            X[:, col] = block.reshape(-1)
            col += 1

    meta = {
        "H": H, "W": W, "patch_size": ps,
        "nbh": nbh, "nbw": nbw, "num_patches": N
    }
    return X, meta

def main():
    img_path = "../inputs/p6/donald.png"
    out_dir = "outputs_q6"
    os.makedirs(out_dir, exist_ok=True)

    img = Image.open(img_path).convert("L")  # grayscale
    arr = np.array(img, dtype=np.float32)

    X, meta = patch_extract(arr, patch_size=8)

    print(" patch_extract()")
    print(f"Input image: {img_path}  shape={arr.shape}")
    print(f"Cropped shape: {(meta['H'], meta['W'])}")
    print(f"Patch size: {meta['patch_size']}x{meta['patch_size']}")
    print(f"Num patches: {meta['num_patches']}  (nbh={meta['nbh']}, nbw={meta['nbw']})")
    print(f"Output matrix X shape: {X.shape}  (should be 64 x num_patches)")

    np.save(os.path.join(out_dir, "donald_patches.npy"), X)
    np.save(os.path.join(out_dir, "donald_meta.npy"), meta, allow_pickle=True)
    print(f"Saved: {out_dir}/donald_patches.npy and donald_meta.npy")

if __name__ == "__main__":
    main()
