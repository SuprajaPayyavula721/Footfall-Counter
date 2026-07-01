# Footfall Counter Using Computer Vision 🚶‍♂️🚶‍♀️

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![YOLOv8](https://img.shields.io/badge/YOLO-v8n-blue?style=for-the-badge)
![OpenCV](https://img.shields.io/badge/opencv-%23white.svg?style=for-the-badge&logo=opencv&logoColor=white)

## 📌 Overview
A computer vision-based system designed to accurately count the number of people entering and exiting a specific area (like a doorway or corridor) in a video feed. This project demonstrates deep understanding of AI model integration, object tracking logic, and end-to-end computer vision problem-solving.

## 🚀 How It Works
1. **Detection:** Utilizes the highly efficient **YOLOv8n** deep learning model to accurately identify and draw bounding boxes around people in video frames.
2. **Tracking:** Tracks the movement of detected individuals across multiple frames to establish a movement vector.
3. **Counting Logic:** Defines a specific reference line in the video. When a tracked person crosses this line, the system increments the "Enter" or "Exit" counter based on their direction of travel.

## 🛠️ Tech Stack
- **Language:** Python
- **AI/ML:** YOLOv8n (Ultralytics)
- **Computer Vision:** OpenCV
