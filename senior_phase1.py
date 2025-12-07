import cv2
import numpy as np
import mediapipe as mp


mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils
mp_style = mp.solutions.drawing_styles


def angle_between_vectors(a, b):
    a, b = np.array(a, float), np.array(b, float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    cosang = np.dot(a, b) / (na * nb)
    cosang = np.clip(cosang, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))


def inner_angle(a, b, c):
    """Angle at b (e.g. hip or knee)."""
    return angle_between_vectors(a - b, c - b)


def back_angle_correct(hip, shoulder):
    dx = shoulder[0] - hip[0]
    dy = shoulder[1] - hip[1]
    ang = abs(np.degrees(np.arctan2(dy, dx)))
    if ang > 90:
        ang = 180 - ang
    return ang


def smooth_point(new, old, alpha=0.75):
    if old is None:
        return new
    return old * alpha + new * (1 - alpha)


prev_hip = prev_knee = prev_ankle = None
prev_shoulder = prev_elbow = prev_wrist = None
prev_foot = None

video = cv2.VideoCapture("./img/bike2.mov")

with mp_pose.Pose(min_detection_confidence=0.5,
                  model_complexity=1) as pose:

    while True:
        ret, frame = video.read()
        if not ret:
            print("End of video")
            break

        H, W = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        if results.pose_landmarks:

            lm = results.pose_landmarks.landmark

           
            shoulder = np.array([lm[12].x*W, lm[12].y*H])
            hip      = np.array([lm[24].x*W, lm[24].y*H])
            knee     = np.array([lm[26].x*W, lm[26].y*H])
            ankle    = np.array([lm[28].x*W, lm[28].y*H])
            elbow    = np.array([lm[14].x*W, lm[14].y*H])
            wrist    = np.array([lm[16].x*W, lm[16].y*H])
            foot_idx = np.array([lm[32].x*W, lm[32].y*H]) 

            shoulder = smooth_point(shoulder, prev_shoulder)
            hip      = smooth_point(hip, prev_hip)
            knee     = smooth_point(knee, prev_knee)
            ankle    = smooth_point(ankle, prev_ankle)
            elbow    = smooth_point(elbow, prev_elbow)
            wrist    = smooth_point(wrist, prev_wrist)
            foot_idx = smooth_point(foot_idx, prev_foot)

            prev_shoulder = shoulder
            prev_hip = hip
            prev_knee = knee
            prev_ankle = ankle
            prev_elbow = elbow
            prev_wrist = wrist
            prev_foot = foot_idx

            
            knee_angle = inner_angle(hip, knee, ankle)            # 65–145°
            hip_angle  = inner_angle(shoulder, hip, knee)         # 60–110°
            elbow_angle = inner_angle(shoulder, elbow, wrist)     # 150–160°
            ankle_angle = inner_angle(knee, ankle, foot_idx)      # 115–180°
            back_angle = back_angle_correct(hip, shoulder)        


            def draw(txt, val, lo, hi, y):
                color = (0,255,0) if lo <= val <= hi else (0,0,255)
                cv2.putText(frame, f"{txt}: {val:.1f}°",
                            (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                return y + 32

            y = 30
            y = draw("Knee Angle",  knee_angle,  65, 145, y)
            y = draw("Hip Angle",   hip_angle,   60, 110, y)
            y = draw("Elbow Angle", elbow_angle, 150, 160, y)
            y = draw("Ankling",     ankle_angle, 115, 180, y)
            y = draw("Back Angle",  back_angle,  35,  50, y)

 
            mp_draw.draw_landmarks(
                frame, results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_style.get_default_pose_landmarks_style()
            )

        cv2.imshow("Bike Fit Analyzer (Industry Standard Angles)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

video.release()
cv2.destroyAllWindows()