import cv2
import numpy as np
import webcolors
from sklearn.cluster import KMeans

# --- Configuration Constants ---
FACE_DETECTION_INTERVAL = 5
SKIN_TONE_ANALYSIS_INTERVAL = 10
KMEANS_ROI_SIZE = 100
TONE_HISTORY_SIZE = 5

# Load Haar Cascade for face detection
try:
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    if face_cascade.empty():
        raise IOError("Haar cascade file not loaded correctly.")
except Exception as e:
    print(f"Error loading cascade: {e}")
    # Handle error appropriately (e.g., exit or use a placeholder)


# =================================================================
# 🎨 REVISED PRACTICAL COLOR SUGGESTIONS (Unchanged)
# =================================================================
color_suggestions = {
    # Fair/Cool Tones often suit sharp, deep, or jewel tones
    "Fair": ["Black", "White", "Navy Blue", "Dark Green", "True Red"],
    
    # Medium/Neutral Tones often suit mid-range, muted, or soft colors
    "Medium": ["Brown", "Beige", "Olive Green", "Soft Pink", "Teal"],
    
    # Deep/Warm Tones often suit rich, earthy, or bright, warm colors
    "Deep": ["White", "Orange", "Khaki", "Hot Pink", "Royal Blue"] 
}
# =================================================================


def get_dominant_skin_tone(face_roi):
    """
    Get dominant skin tone using K-means clustering.
    Resizes ROI to a smaller fixed size before clustering for speed.
    """
    resized_roi = cv2.resize(face_roi, (KMEANS_ROI_SIZE, KMEANS_ROI_SIZE), interpolation=cv2.INTER_AREA)

    rgb = cv2.cvtColor(resized_roi, cv2.COLOR_BGR2RGB)
    pixels = rgb.reshape(-1, 3)

    try:
        # Reduced n_init to 1 for speed
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=1) 
        kmeans.fit(pixels)

        dominant_color = kmeans.cluster_centers_[np.argmax(np.bincount(kmeans.labels_))]

        dominant_color_bgr = np.uint8([[dominant_color.astype(int)]])
        dominant_color_hsv = cv2.cvtColor(dominant_color_bgr, cv2.COLOR_RGB2HSV)[0][0]
        
        return dominant_color_hsv[2]  # Return Value (brightness)
    except Exception:
        return 0 # Return low brightness on error

# =================================================================
# 💡 REVISED CLASSIFICATION THRESHOLDS
# =================================================================
def classify_tone(avg_v):
    """Adjusted tone classification with lower thresholds for indoor lighting."""
    if avg_v > 160:  # Reduced from 180
        return "Fair"
    elif avg_v > 100: # Reduced from 120
        return "Medium"
    else:
        return "Deep"
# =================================================================

def get_color_rgb(color_name):
    """
    Safely get RGB values for color names (OpenCV BGR format).
    FIXED: Hot Pink BGR value.
    """
    name_lower = color_name.lower()
    try:
        rgb = webcolors.name_to_rgb(name_lower)
        return (int(rgb.blue), int(rgb.green), int(rgb.red))
    except ValueError:
        # Fallback colors for common names (BGR format)
        fallback_colors = {
            "black": (0, 0, 0), "white": (255, 255, 255), 
            "navy blue": (128, 0, 0), "dark green": (0, 100, 0), 
            "true red": (0, 0, 200), "brown": (42, 42, 165), 
            "beige": (220, 245, 245), "olive green": (0, 128, 128), 
            "soft pink": (203, 192, 255), "teal": (128, 128, 0), 
            "orange": (0, 165, 255), "khaki": (140, 230, 240),
            "hot pink": (180, 105, 255), # FIXED: Changed from (255, 105, 180) to show true pink (BGR)
            "royal blue": (225, 105, 65)
        }
        return fallback_colors.get(name_lower, (255, 255, 255))

def improve_face_detection(gray_frame):
    """Apply minimal preprocessing to improve face detection"""
    equalized = cv2.equalizeHist(gray_frame)
    return equalized

# Open webcam with a slightly lower, stable resolution for faster processing
cap = cv2.VideoCapture(0)
W, H = 640, 480
cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
cap.set(cv2.CAP_PROP_FPS, 30) 

# --- Main Loop Setup ---
print(f"Webcam resolution set to: {cap.get(cv2.CAP_PROP_FRAME_WIDTH)}x{cap.get(cv2.CAP_PROP_FRAME_HEIGHT)}")
print("Press 'q' to quit, 's' to save screenshot")
print("NOTE: Brightness thresholds have been adjusted to better classify lighter skin tones in typical indoor lighting.")

frame_count = 0
faces = [] 
stable_tone = None
tone_history = []
stable_avg_v = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Reduced Face Detection Frequency
    if frame_count % FACE_DETECTION_INTERVAL == 0:
        improved_gray = improve_face_detection(gray)
        faces = face_cascade.detectMultiScale(
            improved_gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(80, 80)
        )
    
    # Process the most recently detected face
    if len(faces) > 0:
        x, y, w, h = faces[0]

        # Reduced Skin Tone Analysis Frequency
        if frame_count % SKIN_TONE_ANALYSIS_INTERVAL == 0:
            padding = 10
            x_pad = max(0, x - padding)
            y_pad = max(0, y - padding)
            x_end = min(frame.shape[1], x + w + padding)
            y_end = min(frame.shape[0], y + h + padding)
            
            face_roi = frame[y_pad:y_end, x_pad:x_end]
            
            if face_roi.size > 0:
                avg_v = get_dominant_skin_tone(face_roi)
                
                tone_history.append(avg_v)
                if len(tone_history) > TONE_HISTORY_SIZE:
                    tone_history.pop(0)
                
                stable_avg_v = np.mean(tone_history)
                stable_tone = classify_tone(stable_avg_v)
        
        # Draw rectangle around face
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Display skin tone information
        if stable_tone:
            cv2.putText(frame, f"Skin Tone: {stable_tone}", (x, y-30),
                        cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Brightness: {int(stable_avg_v)}", (x, y-10),
                        cv2.FONT_HERSHEY_DUPLEX, 0.6, (200, 200, 200), 1)

    # Display color suggestions in top-right corner
    if stable_tone:
        suggested_colors = color_suggestions[stable_tone]
        
        start_x = frame.shape[1] - 250
        start_y = 30
        
        cv2.putText(frame, "Suggested Colors (Practical):", (start_x, start_y),
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 2)
        
        # Display color swatches and names
        for i, color in enumerate(suggested_colors):
            color_bgr = get_color_rgb(color)
            y_pos = start_y + 30 + (i * 30)
            
            # Draw color swatch
            cv2.rectangle(frame, (start_x, y_pos),
                          (start_x + 30, y_pos + 25), color_bgr, -1)
            cv2.rectangle(frame, (start_x, y_pos),
                          (start_x + 30, y_pos + 25), (255, 255, 255), 1)
            
            # Display color name
            cv2.putText(frame, color, (start_x + 40, y_pos + 18),
                        cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1)

    # Display information
    cv2.putText(frame, "Press 'q' to quit | 's' to save", (10, 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
    
    cv2.imshow("Live Color Analyzer - Practical Colors & Fixed Tones", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        cv2.imwrite(f"color_analyzer_{frame_count}.jpg", frame)
        print(f"Screenshot saved as color_analyzer_{frame_count}.jpg")
    
    frame_count += 1

cap.release()
cv2.destroyAllWindows()