import numpy as np
import cv2
import time
import winsound
from ultralytics import SAM
from matplotlib import pyplot as plt
import warnings
from PIL import Image



def empty_function(a):
    pass

def system_beep():
    # Set frequency (in Hertz) and duration (in milliseconds)
    frequency = 2500  # Example: 2500 Hz
    duration = 1000   # Example: 1000 milliseconds (1 second)
    winsound.Beep(frequency, duration)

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


def SAM2_execute(capture, file_name):

    print("Executing SAM...")
    
    file_name = file_name[:-7]
    
    model_name = "sam2.1_s.pt"
    
    # Load a model
    model = SAM(model_name)

    #results = model(capture, bboxes=[0, 0, 639, 479], device = "cpu")

    #results = model(capture)
    
    #results = model(capture, points=[100, 100], labels=[1], device = "cuda", conf=0.4) #alternatively device = "cpu" or device = "cuda"
    
    results = model(capture, points=[0, 0], labels=[1], device = "cuda", conf=0.4) #alternatively device = "cpu" or device = "cuda"

    #results = model.predict(capture, conf=0.25)

    print("\n***Executing SAM***\n")

    instance_counter = 0
    
    for result in results:
        
        #result.show()
        
        boxes = results[0].boxes.xyxy  # Bounding boxes
        confidences = results[0].boxes.conf
        class_ids = results[0].boxes.cls
        
        print("Boxes: ", boxes)
        print("Confidences: ", confidences)
        print("Class IDs: ", class_ids)
        
        
        mask = result.masks
        print('\n\n\n*******mask****\n')
        print(type(mask))
        print(mask)
        print('\n\n\n******mask array****\n')
        mask_array = mask.data[0].cpu().numpy()
        print(type(mask_array))
        print(mask_array)
        
        '''
        plt.imshow(mask_array, alpha=0.5, cmap='viridis')
        plt.axis('off')
        #plt.title('SAM Segmentation Results')
        plt.savefig('adaptedSAM_binary.jpg')
        plt.show(block = False)
        '''
        
        #Creating a black and white mask
        image_data_bw = (255 - mask_array * 255).astype(np.uint8)

        # Create a Pillow Image object from the numpy array in 'L' (grayscale) mode
        image_bw = Image.fromarray(image_data_bw, mode='L')

        # Save the image as a JPG file
        image_bw.save('adaptedSAM_binary' + file_name + '.jpg')
        
        myTensor = results[0].boxes.xyxy[0]
        list_from_tensor = myTensor.tolist()
        
        
        instance_counter += 1
                
        filename = "adaptedSAM_image_selection_" + file_name + str(instance_counter) + ".jpg"
        
        cropped_image = capture[int(list_from_tensor[1]):int(list_from_tensor[3]), int(list_from_tensor[0]):int(list_from_tensor[2])]
        
        cv2.imshow("Cropped image", cropped_image)        
        
        cv2.imwrite(filename, cropped_image)

    return
    

time.sleep(1)

#***********************************************************
#INSERT all variables below

warnings.filterwarnings('ignore')

image_path_t0 = 'Image_wf4hz2_t0.jpg'

image_path_t1 = 'Image_wf4hz2_t1.jpg'

threshold = 70 #the threshold for binary image deduction

threshold_mask = 3 #put 2 to destroy black points inside the deducted figure

#**********************************************************

#SHOT 1
system_beep()

time.sleep(1)

initFrame = cv2.imread(image_path_t0, cv2.IMREAD_COLOR)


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
    
    
initFrame2 = cv2.imread(image_path_t1, cv2.IMREAD_COLOR)


# Check if the image was loaded successfully
if initFrame2 is None:
    print(f"Error: Could not load image from {image_path_t1}")
else:
    print(f"Image loaded successfully from {image_path_t1}")
    # You can now work with the 'image' object, which is a NumPy array
    # For example, to display the image:
    cv2.imshow('Loaded Image t1', initFrame2)
    cv2.waitKey(1) # Wait for a key press to close the window
    #cv2.destroyAllWindows() # Destroy all OpenCV windows


# Calculate absolute difference between array1 and array2
abs_diff = np.abs(initFrame.astype(np.int16) - initFrame2.astype(np.int16))

# Create a mask of new pixels where the difference exceeds the threshold
new_pixels_mask = np.any(abs_diff > threshold, axis = 2)

# Create a third image of zeros (black image)
result4 = np.zeros_like(initFrame2, dtype=np.uint8)

# Copy over pixels from array2 where new_pixels_mask is True
result4[new_pixels_mask] = initFrame2[new_pixels_mask]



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
result4[internal_black] = initFrame2[internal_black]

result4[100][100] = [0, 0, 0]

cv2.imwrite('result4.jpg', result4)


cv2.imshow('Result 4', result4)

cv2.waitKey(1) # Wait for a key press to close the window

SAM2_execute(result4, image_path_t1)

cv2.waitKey(10) # Wait for a key press to close the window

cv2.destroyAllWindows()
