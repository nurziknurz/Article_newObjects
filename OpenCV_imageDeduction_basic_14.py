import numpy as np
import cv2
import time
import winsound
from ultralytics import SAM
import torch
from matplotlib import pyplot as plt
from PIL import Image
import warnings




def empty_function(a):
    pass

def system_beep():
    # Set frequency (in Hertz) and duration (in milliseconds)
    frequency = 2500  # Example: 2500 Hz
    duration = 1000   # Example: 1000 milliseconds (1 second)
    winsound.Beep(frequency, duration)
    
def cosine_similarity_images(img1, img2, eps=1e-8):
    """
    Compute cosine similarity between corresponding pixels of two RGB images.

    Args:
        img1: numpy array of shape (H, W, 3)
        img2: numpy array of shape (H, W, 3)
        eps: small value to avoid division by zero

    Returns:
        similarity: numpy array of shape (H, W) with cosine similarity values
    """
    # Ensure float type for division
    img1 = img1.astype(np.float32)
    img2 = img2.astype(np.float32)
    
    # Dot product along the color channel
    dot = np.sum(img1 * img2, axis=-1)
    
    # Norms of each pixel vector
    norm1 = np.linalg.norm(img1, axis=-1)
    norm2 = np.linalg.norm(img2, axis=-1)
    
    # Cosine similarity
    similarity = dot / (norm1 * norm2 + eps)
    
    print('******img1*******\n\n\n')
    print(img1)
    print('******img2*******\n\n\n')
    print(img2)
    print('******similarity*******\n\n\n')
    print(similarity)
    
    return similarity

def match_brightness_contrast(img1, img2):
    # convert to LAB color space for better brightness/contrast control
    img1_lab = cv2.cvtColor(img1, cv2.COLOR_BGR2LAB)
    img2_lab = cv2.cvtColor(img2, cv2.COLOR_BGR2LAB)
    
    # split the LAB channels
    l1, a1, b1 = cv2.split(img1_lab)
    l2, a2, b2 = cv2.split(img2_lab)
    
    # match the mean and standard deviation of the L (lightness) channel
    mean1, std1 = l1.mean(), l1.std()
    mean2, std2 = l2.mean(), l2.std()
    
    # avoid division by zero
    if std2 == 0:
        std2 = 1
    
    l2_matched = ((l2 - mean2) * (std1 / std2)) + mean1
    l2_matched = np.clip(l2_matched, 0, 255).astype(np.uint8)
    
    # merge back with original a and b channels
    img2_lab_matched = cv2.merge((l2_matched, a2, b2))
    img2_bgr_matched = cv2.cvtColor(img2_lab_matched, cv2.COLOR_LAB2BGR)
    return img2_bgr_matched


def SAM2_execute(capture):

    print("\n\n\n******  Executing SAM... *****")
    
    model_name = "sam2.1_s.pt"
    
    # Load a model
    model = SAM(model_name)

    #results = model(capture, bboxes=[0, 0, 639, 479], device = "cpu")

    #results = model(capture)

    #results = model.predict(capture, conf=0.25)

    results = model(capture, points=[100, 100], labels=[1], device = "cuda", conf=0.4) #alternatively device = "cpu" or device = "cuda"

    print("len of results: ", len(results))

    print("\n***\n")
    
    for result in results:
        
        #result.show()
        
        #boxes = results[0].boxes.xyxy  # Bounding boxes
        #confidences = results[0].boxes.conf
        #class_ids = results[0].boxes.cls
        
        #print("Boxes: ", boxes)
        #print("Confidences: ", confidences)
        #print("Class IDs: ", class_ids)
        
        
        mask = result.masks
        #print(type(mask))
        mask_array = mask.data[0].cpu().numpy()
        #print(type(mask_array))
        #print(mask_array)
        #plt.imshow(mask_array, alpha=0.5, cmap='viridis')
        #plt.axis('off')
        #plt.title('SAM Segmentation Results')
        #plt.show(block = False)
        
        #myTensor = results[0].boxes.xyxy[0]
        #list_from_tensor = myTensor.tolist()
        #print(int(list_from_tensor[0]))
        
        
        #instance_counter += 1
                
        #filename = "image_selection_" + str(instance_counter) + ".jpg"
        
        #cropped_image = capture[int(list_from_tensor[1]):int(list_from_tensor[3]), int(list_from_tensor[0]):int(list_from_tensor[2])]
        
        #cv2.imshow("Cropped image", cropped_image)        
        #cv2.imwrite(filename, cropped_image)

    return mask_array
    
def delete_distorshions(image):
    
    # Create a copy of the image to modify
    processed_image = image.copy()
    
    # Get image dimensions
    height, width, _ = image.shape
    
    # Iterate through each pixel (excluding border pixels)
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            # Check if current pixel is non-black
            if np.any(image[y, x] > 0):
                # Count non-black neighbors in 8-neighborhood
                non_black_neighbors = 0
                
                # Check all 8 surrounding pixels
                for dy in [-1, 0, 1]:
                    for dx in [-1, 0, 1]:
                        if dy == 0 and dx == 0:
                            continue  # Skip the current pixel itself
                        if np.any(image[y + dy, x + dx] > 0):
                            non_black_neighbors += 1
                
                # If only one non-black neighbor (the current pixel is non-black,
                # but all neighbors except one are black), turn current pixel black
                if non_black_neighbors <= 3:
                    processed_image[y, x] = [0, 0, 0]

    return processed_image



time.sleep(0)

#warnings.filterwarnings('ignore')

cv2.namedWindow("Parameters")

cv2.resizeWindow("Parameters", 640, 100)

cv2.createTrackbar("Threshold", "Parameters", 0, 1000, empty_function)

cv2.createTrackbar("Mask", "Parameters", 1, 15, empty_function)



cap = cv2.VideoCapture(1) #Put the correct WebCam number here
initRet_0, initFrame_0 = cap.read() #Making a zero-shot, because the camera makes the first shot with dirt

#SHOT 1
system_beep()

time.sleep(1)

initRet, initFrame = cap.read() #Get initial frame

print(initFrame.shape)

print(type(initFrame))

#print(initFrame)

#print(initFrame[0][0])

cv2.imshow('Initial frame', initFrame)

#initFrame = cv2.cvtColor(initFrame, cv2.COLOR_BGR2GRAY)


print("\n***Frame 1 ****")

print(initFrame.shape)

print(type(initFrame))

#print(initFrame)

#cv2.imshow('Grey frame', initFrame)

print(initFrame[0])

print(initFrame[0][0])

print(type(initFrame[0][0]))


time.sleep(3)

system_beep()

time.sleep(3)

system_beep()

time.sleep(1)


while True:

    #SHOT 2
    #print("\n\n\n\n***Init frame 2***\n")

    initRet2, initFrame2 = cap.read() #Get initial frame

    initFrame2 = match_brightness_contrast(initFrame, initFrame2)

    """
    print(initFrame2.shape)

    print(type(initFrame2))

    print(initFrame2)
    """ 

    #initFrame2 = cv2.cvtColor(initFrame2, cv2.COLOR_BGR2GRAY)

    cv2.imshow('Initial frame 2', initFrame2)

    #RESULT 4 by Cursor
    #print("\nResult 4\n")

    # Define a threshold value (e.g., 30)
    #threshold = 30

    threshold = cv2.getTrackbarPos("Threshold", "Parameters")

    # Calculate absolute difference between array1 and array2
    #abs_diff = np.abs(initFrame.astype(np.int16) - initFrame2.astype(np.int16))
    #abs_diff = (initFrame.astype(np.int16) - initFrame2.astype(np.int16))^2
    abs_diff = cosine_similarity_images(initFrame, initFrame2)

    # Create a mask of new pixels where the difference exceeds the threshold
    #new_pixels_mask = np.any(abs_diff > (threshold - 200)/200, axis = 1)
    new_pixels_mask = abs_diff < (threshold)/100000 + 0.99

    # Create a third image of zeros (black image)
    result4 = np.zeros_like(initFrame2, dtype=np.uint8)

    # Copy over pixels from array2 where new_pixels_mask is True
    result4[new_pixels_mask] = initFrame2[new_pixels_mask]

    
    threshold_mask = cv2.getTrackbarPos("Mask", "Parameters")

    # Step 1: Black mask
    black_mask = np.all(result4 == 0, axis=2).astype(np.uint8)

    # Step 2: Find border-connected black regions
    h, w = black_mask.shape
    flood_mask = black_mask.copy()
    mask = np.zeros((h+2, w+2), dtype=np.uint8)  # OpenCV requires extra padding

    # Flood fill from every black pixel on the border
    for i in range(h):
        for j in range(w):
            if (i == 0 or i == h-1 or j == 0 or j == w-1) and flood_mask[i, j] == 1:
                cv2.floodFill(flood_mask, mask, (j, i), threshold_mask)

    border_connected = (flood_mask == threshold_mask)

    # Step 3: Internal black = black but not border-connected
    internal_black = (black_mask == 1) & (~border_connected)

    # Step 4: Set internal black pixels to white
    #result4[internal_black] = [255, 255, 255]
    result4[internal_black] = initFrame2[internal_black]

    cv2.imshow('Result 44', result4)
    
    #result4 = delete_distorshions(result4)

    #cv2.imshow('Result 4 undistorted', result4)

    result4[100][100] = [0, 0, 0]
    mask_from_SAM = SAM2_execute(result4)
    mask_indices = np.where(mask_from_SAM)  # Get indices where mask is False

    faded_Frame2 = initFrame2.copy()
    faded_Frame2[mask_indices] = initFrame2[mask_indices]* 0.25  # Reduce intensity by 50%

    cv2.imshow('Faded', faded_Frame2)


    key = cv2.waitKey(1)

    if cv2.waitKey(1) == ord('q'):
        break
    

cap.release() #release camera resource

cv2.destroyAllWindows()
