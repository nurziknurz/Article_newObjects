import cv2
import numpy as np
from scipy import linalg

def create_change_mask(path1, path2, threshold=0.1, num_slow=1):
    """
    Create a binary change mask between two JPG images using Slow Feature Analysis (SFA).
    
    Args:
    - path1 (str): Path to the first JPG image.
    - path2 (str): Path to the second JPG image.
    - threshold (float): Threshold for binarizing the change map (0-1 scale).
    - num_slow (int): Number of slowest features to discard (assumes they are invariant).
    
    Returns:
    - mask (np.ndarray): Binary mask (same size as input images, 0=unchanged, 255=changed).
    """
    # Load images as float32 (BGR format, but treated as 3-band data)
    img1 = cv2.imread(path1).astype(np.float32)
    img2 = cv2.imread(path2).astype(np.float32)
    
    if img1.shape != img2.shape:
        raise ValueError("Images must have the same dimensions.")
    
    h, w, b = img1.shape  # b should be 3 for RGB
    n_pixels = h * w
    
    # Reshape to (n_pixels, b)
    img1_flat = img1.reshape(n_pixels, b)
    img2_flat = img2.reshape(n_pixels, b)
    
    # Compute all data points for covariance (across both images)
    all_data = np.vstack((img1_flat, img2_flat))  # (2 * n_pixels, b)
    mean = np.mean(all_data, axis=0)
    centered = all_data - mean
    # Covariance matrix B = <x x^T> (sample covariance)
    B = np.dot(centered.T, centered) / (all_data.shape[0] - 1)
    
    # Compute differences (derivatives) for each pixel
    diff = img2_flat - img1_flat  # (n_pixels, b)
    mean_diff = np.mean(diff, axis=0)
    diff_centered = diff - mean_diff
    # Covariance matrix A = <dot_x dot_x^T>
    A = np.dot(diff_centered.T, diff_centered) / (n_pixels - 1)
    
    try:
        # Solve generalized eigenvalue problem: A w = lambda B w
        # Eigenvalues sorted ascending (small lambda = slow features)
        lambdas, W = linalg.eigh(A, B)
        
        # Select fast features (largest lambdas, i.e., changing directions)
        num_fast = max(0, b - num_slow)
        if num_fast == 0:
            raise ValueError("num_slow too large; no fast features left.")
        W_fast = W[:, -num_fast:]  # Last num_fast columns (fastest)
        
        # Project differences onto fast subspace
        proj = np.dot(diff, W_fast)  # (n_pixels, num_fast)
        # Compute change intensity as squared norm
        change_map = np.sum(proj ** 2, axis=1)  # (n_pixels,)
    
    except (linalg.LinAlgError, ValueError) as e:
        # Fallback to simple differencing if eigenvalue problem fails (e.g., singular matrices)
        print(f"SFA failed ({e}); falling back to simple difference thresholding.")
        diff_norm = np.linalg.norm(img2_flat - img1_flat, axis=1)
        change_map = diff_norm ** 2
    
    # Reshape to image
    change_map = change_map.reshape(h, w)
    
    # Normalize to [0, 1]
    if change_map.max() > change_map.min():
        change_map = (change_map - change_map.min()) / (change_map.max() - change_map.min())
    else:
        change_map = np.zeros_like(change_map)
    
    # Binarize
    mask = (change_map > threshold).astype(np.uint8) * 255
    
    return mask

# Example usage
if __name__ == "__main__":
    mask = create_change_mask("Image_wf4hz2_t0.jpg", "Image_wf4hz2_t1.jpg", threshold=0.1, num_slow=1)
    cv2.imwrite("SFA_2.jpg", mask)
    print("Binary change mask saved as 'SFA_2.jpg'.")
