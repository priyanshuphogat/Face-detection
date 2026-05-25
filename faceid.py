import cv2
import face_recognition
import os
import numpy as np
import time

# ================= CONFIG =================
DATA_DIR = "face_data"
os.makedirs(DATA_DIR, exist_ok=True)

# ================= LOAD DATABASE =================
def load_faces():
    known_encodings = []
    known_names = []

    for person in os.listdir(DATA_DIR):
        person_path = os.path.join(DATA_DIR, person)

        if not os.path.isdir(person_path):
            continue

        for img_name in os.listdir(person_path):
            img_path = os.path.join(person_path, img_name)

            if not os.path.isfile(img_path):
                continue

            try:
                image = face_recognition.load_image_file(img_path)
                encodings = face_recognition.face_encodings(image)

                if len(encodings) > 0:
                    known_encodings.append(encodings[0])
                    known_names.append(person)
            except:
                continue

    print("✅ Loaded:", set(known_names))
    return known_encodings, known_names


# ================= MAIN =================
def main():
    print("🚀 Face Recognition Started")
    print("👉 Press S to save face")
    print("👉 Press Q to quit")

    known_encodings, known_names = load_faces()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Camera not working")
        return

    last_spoken = {}
    frame_count = 0

    face_locations = []
    face_encodings = []
    face_names = []

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)

        # 🔥 Resize for speed
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        frame_count += 1

        # 🔥 Process every 3rd frame
        if frame_count % 3 == 0:
            face_locations = face_recognition.face_locations(rgb_small, model="hog")
            face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

            face_names = []

            for face_encoding in face_encodings:
                name = "UNKNOWN"

                if len(known_encodings) > 0:
                    distances = face_recognition.face_distance(known_encodings, face_encoding)
                    best_match_index = np.argmin(distances)

                    if distances[best_match_index] < 0.5:
                        name = known_names[best_match_index]

                face_names.append(name)

        current_time = time.time()

        # Draw boxes
        for (top, right, bottom, left), name in zip(face_locations, face_names):
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            color = (0,255,0) if name != "UNKNOWN" else (0,0,255)

            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.putText(frame, name, (left, top-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            # 🔊 Voice alert
            if name != "UNKNOWN":
                if name not in last_spoken or current_time - last_spoken[name] > 5:
                    print(f"🔊 {name} detected")
                    os.system(f"say {name} detected")
                    last_spoken[name] = current_time

        cv2.imshow("Face Recognition", frame)

        # ================= KEY HANDLING =================
        key = cv2.waitKey(10) & 0xFF

        # DEBUG (optional)
        # print("Key:", key)

        # 💾 SAVE MULTIPLE IMAGES
        if key == ord('s') or key == ord('S'):
            print("📸 Save triggered")

            name = input("Enter name: ")
            person_dir = os.path.join(DATA_DIR, name)
            os.makedirs(person_dir, exist_ok=True)

            print("📸 Capturing 20 samples...")
            count = 0

            while count < 20:
                ret, frame = cap.read()
                if not ret:
                    continue

                frame = cv2.flip(frame, 1)
                cv2.imshow("Capturing...", frame)

                file_path = os.path.join(person_dir, f"{count}.jpg")
                cv2.imwrite(file_path, frame)

                count += 1
                print(f"Saved {count}/20")

                cv2.waitKey(200)

            print("✅ Done capturing")

            # reload database
            known_encodings, known_names = load_faces()

        # ❌ EXIT
        if key == ord('q') or key == ord('Q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# ================= RUN =================
if __name__ == "__main__":
    main()