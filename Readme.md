# Footfall Counter Using Computer Vision

## Introduction
This project is about counting how many people move across a particular area in a video. The idea is to detect people, follow their movement across the video frames, and decide whether they are entering or exiting by checking if they cross a specific reference line. 

## Method and Working Explanation
To detect people in the video, I used a pre-trained model called YOLOv8n. It is a deep learning model that can identify objects in images or video frames. Here, it is used specifically to detect humans. Once a person is detected, the bounding box coordinates are used to locate them in each frame.

However, just detecting people is not enough. We need to make sure the person is recognized consistently across frames. For that, I used a tracking method called ByteTrack. This method assigns a unique ID to every person, so they are not counted multiple times while they are still visible in the video.

Next, a straight line is defined on the video frame. This line acts as the counting point. Whenever a person crosses this line, we check the direction they are moving in. If the person crosses from one side of the line to the other side, it indicates either an entry or exit.

## Counting Logic Explained
Each detected person has a bounding box. The center point (centroid) of this box is calculated as:

cx = (x1 + x2) / 2
cy = (y1 + y2) / 2


To understand on which side of the line the person is, a simple side-checking formula is used. This formula returns either a positive or negative value which indicates the side of the line.

- If the value changes from negative to positive between frames, it means the person moved across the line in one direction (counted as entry).
- If it changes from positive to negative, then the person moved in the opposite direction (counted as exit).

This way, each person is counted based on their movement direction rather than just passing through the frame.

## Video Used
The video used here is an anime scene taken from an online source, which contains multiple  persons entering and exiting. This video was used only for demonstration and testing of the logic. The method works similarly on real-world video recordings.

## How to Run the Program
### Install Dependencies
Make sure Python is installed. Then run:
pip install ultralytics opencv-python numpy

### Running the Script
Use the command below:

python footfallcount.py --source input_video.mp4 --roi 0,300,1280,300 --show --save output.mp4

Explanation of the command:

--source input_video.mp4 → This is the input video file I used.

--roi 0,300,1280,300 → This sets the counting line horizontally across the frame at y = 300.

--flip-direction → I used this because the default direction for entry/exit was opposite for my video, so this option reversed it.

--show → Displays the video with bounding boxes and counts while processing.

--save result.mp4 → Saves the processed output video to a file named result.mp4.

## Output
The processed video will display:
- Bounding boxes around each detected person
- A label above each person
- A line across the frame that acts as the counting boundary
- Entry and exit counts continuously updated on the screen

At the end, the program prints the final counts in the terminal. For example:
Final Count -> Entries: 2, Exits: 4

## Conclusion
This project demonstrates the integration of object detection, tracking, and logical event counting to measure how people move through a region in a video. The same idea can be extended to real-time surveillance and crowd monitoring systems.

***NOTE***
*****During testing, the full 4-minute video worked as expected and the model detected only the people in the scene. However, when I used a shorter cropped version of the same video, the dustbin was sometimes detected as a person. This happened because when the frame is smaller or the object appears in a different scale, the model may confuse objects with a similar shape or size. I tried adjusting the detection confidence and filtering small bounding boxes to fix this, but due to time limitations I couldn’t fully refine it before submission. The main counting logic is working correctly, and the detection filtering just needs a bit more fine-tuning.*****