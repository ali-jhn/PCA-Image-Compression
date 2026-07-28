import os
import numpy as np

def reconstruct_patches(mean, Uk, Y):
    """
    mean: (d,)
    Uk: (d,K)
    Y: (K,N)
    returns Xhat: (d,N)
    """
    return mean[:, None] + Uk @ Y

def mse(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    return float(np.mean((a - b) ** 2))

def main():
    out_dir = "outputs_q6"
    Ks = [2, 5, 10, 20]

    print("Patch Reconstruction MSE")

    for K in Ks:
        comp_path = os.path.join(out_dir, f"donald_compressed_K{K}.npz")
        data = np.load(comp_path, allow_pickle=True)
        mean = data["mean"].astype(np.float64)
        Uk = data["Uk"].astype(np.float64)
        Y = data["Y"].astype(np.float64)
        meta = data["meta"].item()

        # For MSE against original patches, we need original X:
        # easiest is to re-load it if saved earlier, else user can run p6a first.
        X_path = os.path.join(out_dir, "donald_patches.npy")
        if not os.path.exists(X_path):
            raise FileNotFoundError("Run p6a.py first to create outputs_q6/donald_patches.npy")

        X = np.load(X_path).astype(np.float64)

        Xhat = reconstruct_patches(mean, Uk, Y)
        err = mse(X, Xhat)

        # Save reconstructed patches if desired
        np.save(os.path.join(out_dir, f"donald_recon_patches_K{K}.npy"), Xhat.astype(np.float32))

        print(f"K={K:2d}: patches reconstructed shape={Xhat.shape}, MSE={err:.4f}")

if __name__ == "__main__":
    main()
