#This is a program to create a pair of two consequent images (bitemporal images - one before the change and one after the change (within a time delay)

import cv2
import time
import winsound
import random
import string

def make_beep():
    
        # Set the frequency (in Hertz) and duration (in milliseconds)
    frequency = 2500  # Example: 2500 Hz
    duration = 1000   # Example: 1000 ms (1 second)
    
    winsound.Beep(frequency, duration)
    
    
    
def generate_random_string(length):
    """
    Generates a random string of a specified length using lowercase letters and digits.
    """
    characters = string.ascii_lowercase + string.digits
    random_string = ''.join(random.choice(characters) for _ in range(length))
    return random_string



def capture_consecutive_shots(num_shots=2, delay_between_shots=10, output_prefix="shot"):
    """
    Captures a specified number of consecutive shots from the default webcam
    and saves them as image files.

    Args:
        num_shots (int): The number of shots to capture.
        delay_between_shots (int): The delay in seconds between consecutive shots.
        output_prefix (str): The prefix for the output image filenames.
    """
    cap = cv2.VideoCapture(0)  # 0 indicates the default webcam
    
    ret, frame = cap.read()  # Read a frame from the webcam to avoid disturbances during the first shot
    
    fileSignature = generate_random_string(6) #creating a unique signature for each pair of images
    
    time.sleep(1)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    for i in range(num_shots):
        ret, frame = cap.read()  # Read a frame from the webcam

        if not ret:
            print(f"Error: Could not read frame for shot {i+1}.")
            break

        filename = f"Image_{fileSignature}_t{i}.jpg"
        cv2.imwrite(filename, frame)  # Save the captured frame
        print(f"\nShot {i+1} captured and saved as {filename}")
        make_beep()
        cv2.imshow(filename, frame)
        cv2.waitKey(2)

        if i < num_shots - 1:  # Don't delay after the last shot
            time.sleep(delay_between_shots)
            make_beep()
            time.sleep(5) #INSERT the period between taking pictures
        else:
            cv2.waitKey(5)
            

    cap.release()  # Release the webcam
    cv2.destroyAllWindows() # Close any OpenCV windows
    

if __name__ == "__main__":
    capture_consecutive_shots(num_shots=2, delay_between_shots=5)
