# Sign Language Recognition 👋

This project is a real-time sign language recognition system that uses computer vision to detect and classify hand gestures. It leverages the cvzone library for hand detection and a trained machine learning model to predict different sign language gestures.

## Features

**Real-time Hand Detection**: The system uses a webcam to detect hands in real time.
**Sign Language Recognition**: It can classify several predefined gestures (e.g., 'hello', 'ILY', 'okay', 'peace', 'thank you').
**Data Collection Tool**: Includes a script to easily capture and prepare new images for training a custom model.
**Simple and Clear Interface**: Displays the recognized sign directly on the video feed.

## Project Structure

**datacollection.py**: A script for collecting a dataset of hand gestures. It captures images of a hand, crops the region of interest, and saves a standardized, white-background image to a specified folder.

**test.py**: The main script for real-time sign language recognition. It uses a pre-trained model to classify the hand gesture detected by the webcam.

**tempCodeRunnerFile.py**: An alternative version of the data collection script. It's largely similar to datacollection.py but is configured to detect only one hand.

## Prerequisites

Before running the project, make sure you have the following installed:

- Python 3.x

- OpenCV (cv2)

- cvzone

- numpy

### You can install the necessary Python libraries using pip:

```bash
pip install opencv-python cvzone numpy
```

## How to Use

1. Data Collection (Optional)
   If you want to train your own model or add new gestures, use the datacollection.py script.

Run the script: python datacollection.py

Point your webcam at your hand, making the desired gesture.

Press the 's' key to save the current frame as a processed image.

Press the 'q' key to quit.

The images will be saved in the folder specified in the script (e.g., data/thank you).

2. Sign Language Recognition
   To run the real-time recognition system, you'll need a pre-trained model and a corresponding labels file. The provided test.py script is set up to use keras_model.h5 and labels.txt.

Ensure your model files (keras_model.h5 and labels.txt) are in the correct directory as specified in the script.

Run the main script: python test.py

The webcam feed will open, and a bounding box will appear around your hand. The recognized sign will be displayed above the bounding box.

Press the 'q' key to exit.

## Scripts Explained 📖

### datacollection.py and tempCodeRunnerFile.py

#### These scripts perform the following key steps:

Initialize the webcam and the HandDetector from cvzone.

Continuously read frames from the webcam.

Detect a hand and get its bounding box coordinates.

Crop the image to the bounding box region, adding a small offset.

Resize the cropped image to a standardized 300x300 size, maintaining the aspect ratio.

Place the resized image on a white background, centered.

Display the raw and processed images.

Save the processed image to the specified folder when the 's' key is pressed.

### test.py

#### This is the core recognition script:

Initializes the webcam, the HandDetector, and the Classifier from cvzone, loading the pre-trained model and labels.

The main loop reads frames and detects hands, similar to the data collection scripts.

The processed image (cropped, resized, and on a white background) is passed to the classifier.

The getPrediction method returns the predicted label and a confidence score.

The script then draws a rectangle around the hand and displays the predicted label on the screen.
