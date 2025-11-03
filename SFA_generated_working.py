import cv2

def compare_images_sfa():
    import numpy as np
    from PIL import Image
    from sklearn.decomposition import PCA

    image_path_t0 = 'Image_wf4hz2_t0.jpg'

    image_path_t1 = 'Image_wf4hz2_t1.jpg'

    initFrame = cv2.imread(image_path_t0, cv2.IMREAD_GRAYSCALE)

    # Check if the image was loaded successfully
    if initFrame is None:
        print(f"Error: Could not load image from {image_path_t0}")
    else:
        print(f"Image loaded successfully from {image_path_t0}")
        # You can now work with the 'image' object, which is a NumPy array
        # For example, to display the image:
        cv2.imshow('Loaded Image t0', initFrame)
        cv2.waitKey(1) # Wait for a key press to close the window
        #cv2.destroyAllWindows() # Destroy all OpenCV windows
        
        
    initFrame2 = cv2.imread(image_path_t1, cv2.IMREAD_GRAYSCALE)


    # Check if the image was loaded successfully
    if initFrame2 is None:
        print(f"Error: Could not load image from {image_path_t1}")
    else:
        print(f"Image loaded successfully from {image_path_t1}")
        # You can now work with the 'image' object, which is a NumPy array
        # For example, to display the image:
        cv2.imshow('Loaded Image t1', initFrame2)
        cv2.waitKey(1) # Wait for a key press to close the window
    
    # Convert to numpy arrays
    arr1 = np.array(initFrame).astype(float)
    arr2 = np.array(initFrame2).astype(float)
    
    # Ensure same dimensions
    if arr1.shape != arr2.shape:
        raise ValueError("Images must have the same dimensions")
    
    # Reshape to 2D (pixels x 1 feature)
    pixels = arr1.size
    X1 = arr1.reshape(-1, 1)
    X2 = arr2.reshape(-1, 1)
    
    # Simple SFA-inspired approach using PCA to find slow features
    # Combine both images for PCA training
    X_combined = np.vstack([X1, X2])
    
    # Apply PCA to find principal components
    pca = PCA(n_components=1)
    pca.fit(X_combined)
    
    # Transform both images using the learned PCA
    transformed1 = pca.transform(X1)
    transformed2 = pca.transform(X2)
    
    # Calculate the difference in the transformed space
    diff = np.abs(transformed1 - transformed2)
    
    # Reshape difference back to image dimensions
    diff_image = diff.reshape(arr1.shape)
    
    # Threshold to create binary change mask
    threshold = np.mean(diff_image) + 2 * np.std(diff_image)
    binary_mask = (diff_image > threshold).astype(np.uint8) * 255
    
    # Save the binary change image
    result_img = Image.fromarray(binary_mask)
    result_img.save('myOutput.jpg')
    
    return binary_mask


result = compare_images_sfa()
