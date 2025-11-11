import cv2
import face_recognition
import numpy as np
from database import load_faces

def real_time_recognition():
    known_names, known_encodings = load_faces()
    cap = cv2.VideoCapture(0)  # Replace with IP camera URL if needed

    if not cap.isOpened():
        print("❌ Could not open webcam.")
        return

    print("🎥 Real-time face recognition started. Press 'Q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to grab frame.")
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect faces
        face_locations = face_recognition.face_locations(rgb_frame)
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            # Compare with known faces using tolerance
            matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=0.5)
            face_distances = face_recognition.face_distance(known_encodings, face_encoding)
            best_match_index = np.argmin(face_distances)

            name = "Unknown"
            if matches[best_match_index]:
                confidence = 1 - face_distances[best_match_index]
                name = f"{known_names[best_match_index]} ({confidence:.2f})"

            # Draw rectangle and label
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.imshow("Face Recognition (Press 'Q' to Quit)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("👋 Exiting...")
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    real_time_recognition()