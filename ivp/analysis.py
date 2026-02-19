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
    # Fallback to general file path if data path fails
    face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
    if face_cascade.empty():
         print(f"Error loading cascade: {e}")
         # Handle error appropriately (e.g., exit or use a placeholder)


# =================================================================
# 🎨 REVISED COLOR SUGGESTIONS: COMMON WARDROBE BASICS
# =================================================================
# Focusing on universally available and highly wearable colors.
color_suggestions_detailed = {
    "Fair": {
        "Neutrals": ["White", "Light Gray", "Tan (Khaki)"],
        "Warm": ["Light Pink", "Denim Blue", "Soft Peach"],
        "Cool": ["Navy Blue", "Charcoal Gray", "Burgundy"]
    },
    "Medium": {
        "Neutrals": ["Black", "White", "Beige (Cream)", "Medium Gray"],
        "Warm": ["Olive Green", "Brown", "Coral"],
        "Cool": ["Royal Blue", "Teal", "Emerald Green"]
    },
    "Deep": {
        "Neutrals": ["Black", "White", "Navy Blue", "Dark Gray"],
        "Warm": ["Mustard Yellow", "True Red", "Rust Brown"],
        "Cool": ["Deep Green", "Cobalt Blue", "Deep Purple"]
    }
}

# Simplified combined list for on-screen display (Top 5 common colors)
color_suggestions = {
    "Fair": ["White", "Navy Blue", "Light Gray", "Light Pink", "Denim Blue"],
    "Medium": ["Black", "White", "Olive Green", "Brown", "Royal Blue"],
    "Deep": ["Black", "White", "Navy Blue", "True Red", "Deep Green"]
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
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=1) 
        kmeans.fit(pixels)

        dominant_color = kmeans.cluster_centers_[np.argmax(np.bincount(kmeans.labels_))]

        dominant_color_bgr = np.uint8([[dominant_color.astype(int)]])
        dominant_color_hsv = cv2.cvtColor(dominant_color_bgr, cv2.COLOR_RGB2HSV)[0][0]
        
        return dominant_color_hsv[2]  # Return Value (brightness)
    except Exception:
        return 0 

def classify_tone(avg_v):
    """Adjusted tone classification with lower thresholds for indoor lighting."""
    if avg_v > 160: 
        return "Fair"
    elif avg_v > 100: 
        return "Medium"
    else:
        return "Deep"

def get_color_rgb(color_name):
    """
    Safely get RGB values for color names (OpenCV BGR format).
    Updated fallbacks for common wardrobe colors.
    """
    name_lower = color_name.lower().replace('-', ' ').strip()
    try:
        rgb = webcolors.name_to_rgb(name_lower)
        return (int(rgb.blue), int(rgb.green), int(rgb.red))
    except ValueError:
        # Fallback colors for common names (BGR format)
        fallback_colors = {
            "black": (0, 0, 0), "white": (255, 255, 255), "navy blue": (128, 0, 0),
            "light gray": (211, 211, 211), "tan (khaki)": (140, 230, 240), "charcoal gray": (80, 80, 80),
            "light pink": (203, 192, 255), "soft peach": (180, 230, 255), "burgundy": (32, 0, 128),
            "denim blue": (200, 100, 0), "beige (cream)": (220, 245, 245), "medium gray": (169, 169, 169),
            "olive green": (0, 128, 128), "brown": (42, 42, 165), "coral": (80, 127, 255),
            "royal blue": (225, 105, 65), "teal": (128, 128, 0), "emerald green": (0, 128, 0),
            "dark gray": (105, 105, 105), "mustard yellow": (0, 255, 255), "true red": (0, 0, 200),
            "rust brown": (0, 50, 180), "deep green": (0, 80, 0), "cobalt blue": (200, 50, 0), 
            "deep purple": (128, 0, 128)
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
        
        cv2.putText(frame, "Suggested Colors (Basics):", (start_x, start_y),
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
    
    cv2.imshow("Live Color Analyzer - Wardrobe Basics", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        cv2.imwrite(f"color_analyzer_{frame_count}.jpg", frame)
        print(f"Screenshot saved as color_analyzer_{frame_count}.jpg")
    
    frame_count += 1

cap.release()
cv2.destroyAllWindows()