"""
Blink Detection using OpenCV (Haar Cascades)
-------------------------------------------

This script detects eye blinks in one or more video files using only OpenCV.
It uses a face detector and an eye detector (Haar cascades) to decide whether
the eyes are visible or closed over consecutive frames, and counts blinks.

How to run
----------
1. Install dependencies (in your Python environment):
   - pip install opencv-python

2. Put your input videos in the same folder as this script, and list them in
   the VIDEO_FILES variable below (e.g., ["movie.mp4", "pdf.mp4"]).

3. Run the script from the terminal:
   - python blink_detect.py

4. The script will:
   - Open each video and show a window with detection overlays.
   - Display live blink counts and status text.
   - Print a final summary table in the terminal.

Notes
-----
- This is a simple, classical-computer-vision approach (no deep learning).
- Blink detection is approximate and depends on video quality, lighting, and
  how well the Haar cascades detect your face and eyes.
"""

import cv2
import time

# ================= Configuration =================
# Video file names
VIDEO_FILES = ["movie.mp4", "pdf.mp4"]

# Number of consecutive frames without detected eyes to count as one blink
# If you get too many blinks, increase this value (e.g. 3 or 4)
# If you miss blinks, decrease this value (e.g. 1 or 2)
CONSEC_FRAMES_THRESHOLD = 2 
# ===========================================

def run_analysis(video_path):
    print(f"Processing video: {video_path} ...")
    
    # 1. Load OpenCV built-in cascades
    # Use cv2.data.haarcascades to locate the files automatically
    face_cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    eye_cascade_path = cv2.data.haarcascades + 'haarcascade_eye.xml' # 或者 haarcascade_eye_tree_eyeglasses.xml

    face_cascade = cv2.CascadeClassifier(face_cascade_path)
    eye_cascade = cv2.CascadeClassifier(eye_cascade_path)

    if face_cascade.empty() or eye_cascade.empty():
        print("Error: Failed to load cascade classifier files. Please check opencv-python installation.")
        return None

    # 2. Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open file {video_path}")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0: fps = 30 # Avoid division by zero

    frame_count = 0
    total_blinks = 0
    closed_eye_frames = 0 # Counter for consecutive closed-eye frames

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Convert to grayscale to improve speed and accuracy
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.3, 
            minNeighbors=5, 
            minSize=(60, 60)
        )

        # Mark the state of this frame
        eyes_detected_now = False

        # Only search for eyes when a face is detected
        if len(faces) > 0:
            # Take the first (largest) face (assuming only one main face)
            (x, y, w, h) = faces[0]
            
            # Draw face rectangle (blue)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

            # Define ROI: search eyes only in the upper part of the face
            roi_gray = gray[y : y + int(h*0.6), x : x + w]
            roi_color = frame[y : y + int(h*0.6), x : x + w]

            # Detect eyes
            eyes = eye_cascade.detectMultiScale(
                roi_gray,
                scaleFactor=1.1,
                minNeighbors=4, # If eyes are not detected, decrease to 3; if too many false positives, increase to 5
                minSize=(20, 20)
            )

            # If at least one eye is found
            if len(eyes) > 0:
                eyes_detected_now = True
                # Draw eye rectangles (green)
                for (ex, ey, ew, eh) in eyes:
                    cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)

            # === Core blink counting logic ===
            if not eyes_detected_now:
                # Face is present but no eyes -> closed-eye frame
                closed_eye_frames += 1
            else:
                # Eyes detected -> open eyes
                # Finalize previous closed-eye segment
                if closed_eye_frames >= CONSEC_FRAMES_THRESHOLD:
                    total_blinks += 1
                    print(f"Blink detected! Total: {total_blinks}")
                
                # Reset counter
                closed_eye_frames = 0
        else:
            # If no face is detected, reset to avoid false positives
            closed_eye_frames = 0

        # Draw status info on frame
        status = "Eyes Open" if eyes_detected_now else "Blinking/Closed"
        color = (0, 255, 0) if eyes_detected_now else (0, 0, 255)

        cv2.putText(frame, f"Blinks: {total_blinks}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, f"Status: {status}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.imshow(f'Analyzing {video_path}', frame)
        
        # Press 'ESC' to quit current video
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    # Compute statistics
    duration = frame_count / fps
    rate = total_blinks / duration if duration > 0 else 0
    
    return {
        "file": video_path,
        "blinks": total_blinks,
        "duration": duration,
        "rate": rate
    }

# ================= Main Program =================
results_list = []

for video_file in VIDEO_FILES:
    result = run_analysis(video_file)
    if result:
        results_list.append(result)

# Print final report
print("\n\n")
print("="*60)
print("             FINAL REPORT (BLINK DETECTION)             ")
print("="*60)
print(f"{'Video File':<15} | {'Duration (s)':<12} | {'Blinks':<8} | {'Rate (Hz)':<10}")
print("-" * 60)

for res in results_list:
    print(f"{res['file']:<15} | {res['duration']:<12.2f} | {res['blinks']:<8} | {res['rate']:<10.4f}")
print("="*60)
print("\nDone.")