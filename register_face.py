
import cv2
import face_recognition
from database import save_face

def capture_and_register():
    # Open camera (0 = default webcam, or use IP camera URL)
    cap = cv2.VideoCapture(0)  # Try changing to 1 or 2 if camera doesn't open

    # ✅ Check if the camera opened successfully
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    print("Camera opened. Press 'S' to save a face or 'Q' to quit.")

    while True:
        ret, frame = cap.read()

        # ✅ Check if frame is valid before using it
        if not ret or frame is None:
            print("Failed to capture frame. Retrying...")
            continue

        cv2.imshow("Register Face (Press 'S' to Save)", frame)
        
        key = cv2.waitKey(1)
        if key == ord('s'):  # Press 'S' to save
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_encodings = face_recognition.face_encodings(rgb_frame)

            if face_encodings:
                name = input("Enter user name: ")
                save_face(name, face_encodings[0])
                print(f"Face registered for {name}!")
                break
            else:
                print("No face detected. Try again.")
        
        elif key == ord('q'):  # Press 'Q' to quit
            print("Exiting without saving.")
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    capture_and_register()
