# Footfall Counter using YOLOv8 and DeepSORT

## Description
This project counts how many people enter or exit an area (like a store entrance) using computer vision.
It uses:
- YOLOv8 for person detection
- DeepSORT for object tracking
- A counting line for entry/exit detection

## Requirements
Install dependencies:
```bash
pip install -r requirements.txt


Use a video file :
python footfall_counter_yolo_deepsort.py --source video.mp4 --output output.mp4


----video.mp4 collect a video source from youtube or you can use pexel site for getting video
---- result.mp4 collect the result part, it show the IN, OUT 

NOTE: My video file size is more then 25MB so I;m unable to upload that video
