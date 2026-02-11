import cv2
import numpy as np
from ultralytics import YOLO


# ==============================
# Load YOLO Model
# ==============================
# You can use yolov8n.pt or your trained model
model = YOLO("yolov8n.pt")


# ==============================
# Lane Detection Functions
# ==============================

def region_of_interest(img):
    height, width = img.shape[:2]

    polygon = np.array([
        [
            (0, height),
            (width, height),
            (width, int(height * 0.6)),
            (0, int(height * 0.6))
        ]
    ])

    mask = np.zeros_like(img)
    cv2.fillPoly(mask, polygon, 255)

    masked = cv2.bitwise_and(img, mask)
    return masked


def detect_edges(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    return edges


def detect_lines(img):
    lines = cv2.HoughLinesP(
        img,
        rho=2,
        theta=np.pi / 180,
        threshold=100,
        minLineLength=40,
        maxLineGap=5
    )
    return lines


def draw_lanes(frame, lines):
    if lines is None:
        return frame

    for line in lines:
        x1, y1, x2, y2 = line[0]
        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)

    return frame


# ==============================
# Object Detection (YOLO)
# ==============================

def detect_objects(frame):
    results = model(frame, stream=True)

    for r in results:
        boxes = r.boxes

        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])

            label = model.names[cls]

            if conf > 0.5:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

                cv2.putText(
                    frame,
                    f"{label} {conf:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 0),
                    2
                )

    return frame


# ==============================
# Main Pipeline
# ==============================

def process_frame(frame):

    # -------- Lane Detection --------
    edges = detect_edges(frame)
    roi = region_of_interest(edges)
    lines = detect_lines(roi)
    lane_frame = draw_lanes(frame.copy(), lines)

    # -------- Object Detection --------
    final_frame = detect_objects(lane_frame)

    return final_frame


# ==============================
# Main Function
# ==============================

def main():

    # Use webcam (0) OR video file
    cap = cv2.VideoCapture(0)
    # cap = cv2.VideoCapture("test_video.mp4")

    if not cap.isOpened():
        print("Error: Cannot open camera/video")
        return

    print("Starting Self-Driving Vision System...")

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.resize(frame, (960, 540))

        output = process_frame(frame)

        cv2.imshow("Self-Driving Car Vision System", output)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
