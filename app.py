import cv2
import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

def calculate_angle(a, b, c):
    """Calculates the angle (in degrees) at vertex b given three 2D points."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    return 360 - angle if angle > 180.0 else angle

def main(video_source=0):
    cap = cv2.VideoCapture(video_source)
    counter = 0
    stage = None  # "up" or "down"

    with mp_pose.Pose(min_detection_confidence=0.6, min_tracking_confidence=0.6) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Convert BGR to RGB for MediaPipe
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = pose.process(image)

            # Convert back to BGR for OpenCV rendering
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            if results.pose_landmarks:
                landmarks = results.pose_landmarks.landmark
                h, w, _ = image.shape

                # Automatically track whichever arm is more visible to the camera
                left_vis = landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].visibility
                right_vis = landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].visibility

                if left_vis >= right_vis:
                    s_idx = mp_pose.PoseLandmark.LEFT_SHOULDER.value
                    e_idx = mp_pose.PoseLandmark.LEFT_ELBOW.value
                    w_idx = mp_pose.PoseLandmark.LEFT_WRIST.value
                else:
                    s_idx = mp_pose.PoseLandmark.RIGHT_SHOULDER.value
                    e_idx = mp_pose.PoseLandmark.RIGHT_ELBOW.value
                    w_idx = mp_pose.PoseLandmark.RIGHT_WRIST.value

                shoulder = [landmarks[s_idx].x * w, landmarks[s_idx].y * h]
                elbow = [landmarks[e_idx].x * w, landmarks[e_idx].y * h]
                wrist = [landmarks[w_idx].x * w, landmarks[w_idx].y * h]

                angle = calculate_angle(shoulder, elbow, wrist)

                # Display angle near elbow (fixed integer tuple for OpenCV)
                cv2.putText(image, f"{int(angle)} deg", (int(elbow[0]), int(elbow[1])),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

                # Rep counting state machine
                if angle > 145:
                    stage = "down"
                if angle < 55 and stage == "down":
                    stage = "up"
                    counter += 1

                mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            # Status HUD box
            cv2.rectangle(image, (0, 0), (260, 85), (30, 30, 30), -1)
            cv2.putText(image, "REPS", (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.putText(image, str(counter), (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 255, 128), 3)
            cv2.putText(image, "STAGE", (130, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.putText(image, stage or "-", (130, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)

            cv2.imshow("Workout Form Analyzer (Press Q to Quit)", image)
            if cv2.waitKey(10) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main(0)