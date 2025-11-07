import argparse
import cv2
from ultralytics import YOLO

# This function is used to read the ROI line coordinates.
# ROI must be entered in the format x1,y1,x2,y2
def roi(input_string):
    try:
        x1, y1, x2, y2 = map(int, input_string.split(','))
        return (x1, y1), (x2, y2)
    except:
        raise argparse.ArgumentTypeError("ROI must be in format: x1,y1,x2,y2")


# This function checks which side of the line a point lies on.
# It helps us detect if a person crosses the line.
def check_line_side(point, line_start, line_end):
    (px, py) = point
    (x1, y1) = line_start
    (x2, y2) = line_end
    return (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)


# This function displays a text label on the video frame.
def draw_text(frame, text, position):
    # Black outline
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 3, cv2.LINE_AA)
    # White text
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)


def main():
    # Argument parser so user can choose video file, ROI line, etc.
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Path to video or webcam index")
    parser.add_argument("--roi", type=roi, default=None, help="ROI line coordinates")
    parser.add_argument("--save", default="output.mp4", help="Filename to save processed video")
    parser.add_argument("--show", action="store_true", help="Show live video output")
    parser.add_argument("--flip-direction", action="store_true", help="Swap meaning of entry and exit if needed")
    args = parser.parse_args()

    # Load YOLO model (person detection)
    model = YOLO("yolov8n.pt")

    # Open video
    video = cv2.VideoCapture(args.source)
    if not video.isOpened():
        print("Could not open the video source.")
        return

    frame_width = int(video.get(3))
    frame_height = int(video.get(4))
    fps = video.get(5) or 30

    # If we doesn't give an ROI line, it draws a vertical line in the center
    if args.roi is None:
        line_start = (frame_width // 2, 0)
        line_end = (frame_width // 2, frame_height)
    else:
        line_start, line_end = args.roi

    # Video writer to save output
    video_writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame_width, frame_height))

    previous_side = {}      # Stores the last known side of each tracked person
    entry_count = 0         # How many entered
    exit_count = 0          # How many exited
    processed_ids = set()   # Prevents counting the same person twice

    # Process the video frame-by-frame with tracking
    for result in model.track(source=args.source, stream=True, tracker="bytetrack.yaml", persist=True):
        frame = result.orig_img

        # Draw the ROI line
        cv2.line(frame, line_start, line_end, (0, 255, 255), 3)

        # If tracking data is available
        if result.boxes and result.boxes.id is not None:
            person_ids = result.boxes.id.cpu().numpy()
            person_boxes = result.boxes.xyxy.cpu().numpy()

            # Loop through each tracked person
            for box, pid in zip(person_boxes, person_ids):
                x1, y1, x2, y2 = map(int, box[:4])

                # Calculate center point of person box
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2

                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                draw_text(frame, "person", (x1, max(0, y1 - 10)))

                # Determine current side of the ROI line
                side_value = check_line_side((center_x, center_y), line_start, line_end)
                current_side = 1 if side_value > 0 else -1

                # If this person has crossed the line and has not been counted yet
                if pid not in processed_ids:
                    if pid in previous_side and previous_side[pid] != current_side:

                        # Decide entry or exit direction
                        if not args.flip_direction:
                            if previous_side[pid] == -1 and current_side == 1:
                                entry_count += 1
                            else:
                                exit_count += 1
                        else:
                            if previous_side[pid] == -1 and current_side == 1:
                                exit_count += 1
                            else:
                                entry_count += 1

                        processed_ids.add(pid)

                previous_side[pid] = current_side

        # Show counts on screen
        draw_text(frame, f"Entries: {entry_count}", (10, 30))
        draw_text(frame, f"Exits: {exit_count}", (10, 65))

        video_writer.write(frame)

        if args.show:
            cv2.imshow("Footfall Counter", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    video.release()
    video_writer.release()
    cv2.destroyAllWindows()

    print(f"Final Count → Entries: {entry_count}, Exits: {exit_count}")


if __name__ == "__main__":
    main()
