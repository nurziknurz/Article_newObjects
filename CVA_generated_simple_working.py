import cv2
import numpy as np

def compare_images_cva(image1_path, image2_path, output_path, threshold=30):
    """
    Compare two images using Change Vector Analysis (CVA) and create a binary mask of changes
    
    Args:
        image1_path: Path to first JPG image
        image2_path: Path to second JPG image  
        output_path: Path to save output binary mask
        threshold: Threshold for change detection (default: 30)
    """
    
    # Read images
    img1 = cv2.imread(image1_path)
    img2 = cv2.imread(image2_path)
    
    if img1 is None or img2 is None:
        print("Error: Could not load one or both images")
        return
    
    # Ensure images have same dimensions
    if img1.shape != img2.shape:
        print("Error: Images have different dimensions")
        return
    
    # Convert to float for calculations
    img1_float = img1.astype(np.float32)
    img2_float = img2.astype(np.float32)
    
    # Calculate difference for each channel (B, G, R)
    diff_b = img2_float[:,:,0] - img1_float[:,:,0]
    diff_g = img2_float[:,:,1] - img1_float[:,:,1]
    diff_r = img2_float[:,:,2] - img1_float[:,:,2]
    
    # Calculate change vector magnitude
    change_magnitude = np.sqrt(diff_b**2 + diff_g**2 + diff_r**2)
    
    # Create binary mask where change magnitude exceeds threshold
    binary_mask = np.where(change_magnitude > threshold, 255, 0).astype(np.uint8)
    
    # Save the binary mask
    cv2.imwrite(output_path, binary_mask)
    
    print(f"Change detection completed. Binary mask saved to {output_path}")
    return binary_mask


compare_images_cva('Image_wf4hz2_t0.jpg', 'Image_wf4hz2_t1.jpg', 'CVA_simple_mask.jpg', threshold=60)
