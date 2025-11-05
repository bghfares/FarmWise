import cv2
import time
from ultralytics import YOLO

# Load YOLO model
model = YOLO("src/best.pt")

def main():
    # Open default camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open video source")
        return

    print("Starting fire detection. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        try:
            # Run prediction on the frame
            results = model.predict(source=frame, conf=0.6, verbose=False)

            # Annotate frame with detection results
            annotated_frame = results[0].plot() if results else frame

            # Show the annotated frame
            cv2.imshow("Fire Detection", annotated_frame)

            # Quit on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        except Exception as e:
            print(f"Error during prediction: {e}")
            continue

    cap.release()
    cv2.destroyAllWindows()
    print("Fire detection stopped.")

if __name__ == "__main__":
    main()
