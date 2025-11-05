import numpy as np

def main():
    patches = np.load('data/patches.npy')
    print(f"Patches shape: {patches.shape}")
    print(f"Patches dtype: {patches.dtype}")
    size_mb = patches.nbytes / (1024 * 1024)
    print(f"Patches size in memory: {size_mb:.2f} MB")

if __name__ == "__main__":
    main()
