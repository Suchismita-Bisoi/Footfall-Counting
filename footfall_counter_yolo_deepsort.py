"""
footfall_counter_yolo_deepsort.py

Footfall counter using YOLOv8 for detection and DeepSORT for tracking.

Usage:
    python footfall_counter_yolo_deepsort.py --source 0
    python footfall_counter_yolo_deepsort.py --source video.mp4 --output result.mp4
"""

import cv2
import argparse
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# ----------------------------
# Counting Line Class
# ----------------------------
class LineCounter:
    def __init__(self, line_position_y, direction='vertical'):
        self.line = line_position_y
        self.direction = direction
        self.count_in = 0
        self.count_out = 0
        self.counted_ids = set()

    def check_crossing(self, track_id, y_prev, y_curr):
        if self.direction == 'vertical':
            # Crossing from top -> bottom
            if y_prev < self.line and y_curr >= self.line:
                if track_id not in self.counted_ids:
                    self.count_in += 1
                    self.counted_ids.add(track_id)
            # Crossing from bottom -> top
            elif y_prev >= self.line and y_curr < self.line:
                if track_id not in self.counted_ids:
                    self.count_out += 1
                    self.counted_ids.add(track_id)

# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="0", help="Video source (0 for webcam or path to file)")
    parser.add_argument("--output", type=str, default=None, help="Path to save output video")
    parser.add_argument("--line_offset", type=int, default=0, help="Vertical offset for counting line (-100..100)")
    parser.add_argument("--display", type=int, default=1, help="Show window (1=yes, 0=no)")
    args = parser.parse_args()

    # --------------------------
    # Load YOLOv8 model (person class only)
    # --------------------------
    model = YOLO("yolov8n.pt")  # you can use yolov8s.pt or yolov8m.pt for more accuracy

    # --------------------------
    # DeepSORT tracker
    # --------------------------
    tracker = DeepSort(max_age=30)

    # Video input
    try:
        src = int(args.source)
        cap = cv2.VideoCapture(src)
    except:
        cap = cv2.VideoCapture(args.source)

    # Get video size
    ret, frame = cap.read()
    if not ret:
        print("❌ Could not read source video")
        return

    H, W = frame.shape[:2]
    line_y = int(H // 2 + (args.line_offset / 100.0) * H)
    counter = LineCounter(line_y)

    writer = None
    prev_positions = {}  # store last y position of each ID

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, stream=True, verbose=False)
        detections = []

        for r in results:
            boxes = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            classes = r.boxes.cls.cpu().numpy()

            for box, conf, cls in zip(boxes, confs, classes):
                if int(cls) == 0 and conf > 0.4:  # class 0 = person
                    x1, y1, x2, y2 = map(int, box)
                    detections.append(([x1, y1, x2 - x1, y2 - y1], conf, "person"))

        tracks = tracker.update_tracks(detections, frame=frame)

        for track in tracks:
            if not track.is_confirmed():
                continue
            track_id = track.track_id
            ltrb = track.to_ltrb()
            x1, y1, x2, y2 = map(int, ltrb)
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            # Draw bounding box & ID
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
            cv2.putText(frame, f"ID {track_id}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # Check line crossing
            if track_id in prev_positions:
                y_prev = prev_positions[track_id]
                counter.check_crossing(track_id, y_prev, cy)
            prev_positions[track_id] = cy

        # Draw counting line
        cv2.line(frame, (0, line_y), (W, line_y), (255, 0, 0), 2)

        # Display counts
        info = [
            ("IN", counter.count_in),
            ("OUT", counter.count_out),
            ("Total Inside", max(0, counter.count_in - counter.count_out))
        ]
        for i, (k, v) in enumerate(info):
            cv2.putText(frame, f"{k}: {v}", (10, 30 + i * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        # Show or save
        if args.display:
            cv2.imshow("Footfall Counter - YOLOv8 + DeepSORT", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if args.output:
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(args.output, fourcc, 20, (W, H))
            writer.write(frame)

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    print("✅ Final Counts:")
    print(f"IN: {counter.count_in}")
    print(f"OUT: {counter.count_out}")
    print(f"Total Inside: {max(0, counter.count_in - counter.count_out)}")


if __name__ == "__main__":
    main()
