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

def patch_reconstruct(Xhat: np.ndarray, meta: dict):
    """
    Xhat: (d, N) reconstructed patches as columns
    returns reconstructed image (H,W)
    """
    ps = meta["patch_size"]
    H, W = meta["H"], meta["W"]
    nbh, nbw = meta["nbh"], meta["nbw"]
    img_rec = np.zeros((H, W), dtype=np.float64)

    col = 0
    for i in range(nbh):
        for j in range(nbw):
            block = Xhat[:, col].reshape(ps, ps)
            img_rec[i*ps:(i+1)*ps, j*ps:(j+1)*ps] = block
            col += 1
    return img_rec

def reconstruct_patches(mean, Uk, Y):
    return mean[:, None] + Uk @ Y

def psnr(orig, rec, max_val=255.0):
    orig = orig.astype(np.float64)
    rec = rec.astype(np.float64)
    mse = np.mean((orig - rec) ** 2)
    if mse < 1e-12:
        return 99.0
    return 10.0 * np.log10((max_val ** 2) / mse)

def main():
    img_path = "../inputs/p6/donald.png"
    out_dir = "outputs_q6"
    os.makedirs(out_dir, exist_ok=True)

    img = Image.open(img_path).convert("L")
    arr = np.array(img, dtype=np.float64)

    # original patches (for meta / cropping consistency)
    X, meta = patch_extract(arr, patch_size=8)
    orig_cropped = arr[:meta["H"], :meta["W"]]

    Ks = [2, 5, 10, 20]
    for K in Ks:
        comp_path = os.path.join(out_dir, f"donald_compressed_K{K}.npz")
        data = np.load(comp_path, allow_pickle=True)
        mean = data["mean"].astype(np.float64)
        Uk = data["Uk"].astype(np.float64)
        Y = data["Y"].astype(np.float64)
        meta2 = data["meta"].item()

        # reconstruct patches and then image
        Xhat = reconstruct_patches(mean, Uk, Y)
        img_rec = patch_reconstruct(Xhat, meta2)
        img_rec_u8 = np.clip(img_rec, 0, 255).astype(np.uint8)

        p = psnr(orig_cropped, img_rec, max_val=255.0)
        print(f"K={K:2d}: PSNR={p:.2f} dB")

        # save image
        Image.fromarray(img_rec_u8).save(os.path.join(out_dir, f"donald_reconstructed_K{K}.png"))

        # side-by-side plot
        plt.figure(figsize=(8, 4))
        plt.subplot(1, 2, 1)
        plt.imshow(orig_cropped, cmap="gray")
        plt.title("Original (cropped)")
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.imshow(img_rec_u8, cmap="gray")
        plt.title(f"Reconstructed (K={K})\nPSNR={p:.2f} dB")
        plt.axis("off")

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"p6e_compare_K{K}.png"), dpi=200)
        plt.close()

    print("\nاثر k (کیفی):")
    print("- K کوچک (مثل 2): تصویر خیلی نرم/بلوکی و جزئیات کم.")
    print("- با افزایش K: جزئیات، بافت‌ها و لبه‌ها بهتر بازسازی می‌شوند ولی حجم نمایش کم‌بعدی بیشتر می‌شود.")
    print("- یک نقطه‌ی تعادل داریم که با کمی افزایش K، کیفیت زیاد بهتر می‌شود؛ بعد از آن بهبود کندتر است.")

if __name__ == "__main__":
    main()
