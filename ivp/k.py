import cv2
import numpy as np
import webcolors
from sklearn.cluster import KMeans

# Load Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Enhanced color suggestions based on color theory
color_suggestions = {
    "Fair": ["Navy Blue", "Burgundy", "Emerald Green", "Purple", "Black"],
    "Medium": ["Teal", "Coral", "Lavender", "Olive Green", "White"],
    "Deep": ["Gold", "Orange", "Royal Blue", "Fuchsia", "Red"]
}

def get_dominant_skin_tone(face_roi):
    """Get dominant skin tone using K-means clustering for better accuracy"""
    # Convert to RGB for better color representation
    rgb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
    
    # Reshape image to be a list of pixels
    pixels = rgb.reshape(-1, 3)
    
    # Use K-means to find dominant colors
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    kmeans.fit(pixels)
    
    # Get the dominant color (cluster center with most pixels)
    dominant_color = kmeans.cluster_centers_[np.argmax(np.bincount(kmeans.labels_))]
    
    # Convert to HSV for brightness analysis
    dominant_color_bgr = np.uint8([[dominant_color.astype(int)]])
    dominant_color_hsv = cv2.cvtColor(dominant_color_bgr, cv2.COLOR_RGB2HSV)[0][0]
    
    return dominant_color_hsv[2]  # Return Value (brightness)

def classify_tone(avg_v):
    """Improved tone classification with better thresholds"""
    if avg_v > 180:
        return "Fair"
    elif avg_v > 120:
        return "Medium"
    else:
        return "Deep"

def get_color_rgb(color_name):
    """Safely get RGB values for color names"""
    try:
        rgb = webcolors.name_to_rgb(color_name.lower())
        return (int(rgb.blue), int(rgb.green), int(rgb.red))  # OpenCV uses BGR
    except ValueError:
        # Fallback colors for common names
        fallback_colors = {
            "navy blue": (128, 0, 0),
            "burgundy": (128, 0, 32),
            "emerald green": (0, 128, 0),
            "purple": (128, 0, 128),
            "black": (0, 0, 0),
            "teal": (128, 128, 0),
            "coral": (128, 128, 255),
            "lavender": (255, 128, 255),
            "olive green": (0, 128, 128),
            "white": (255, 255, 255),
            "gold": (0, 215, 255),
            "orange": (0, 165, 255),
            "royal blue": (255, 105, 65),
            "fuchsia": (255, 0, 255),
            "red": (0, 0, 255)
        }
        return fallback_colors.get(color_name.lower(), (255, 255, 255))

def improve_face_detection(gray_frame):
    """Apply preprocessing to improve face detection"""
    # Apply histogram equalization
    equalized = cv2.equalizeHist(gray_frame)
    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(equalized, (5, 5), 0)
    return blurred

# Open webcam with better resolution
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

print("Press 'q' to quit, 's' to save screenshot")

frame_count = 0
stable_tone = None
tone_history = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip frame horizontally for mirror effect
    frame = cv2.flip(frame, 1)
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    improved_gray = improve_face_detection(gray)
    
    # Detect faces with improved parameters
    faces = face_cascade.detectMultiScale(
        improved_gray, 
        scaleFactor=1.1, 
        minNeighbors=6, 
        minSize=(100, 100)
    )

    for (x, y, w, h) in faces:
        # Expand ROI slightly for better skin tone detection
        padding = 20
        x_pad = max(0, x - padding)
        y_pad = max(0, y - padding)
        w_pad = min(frame.shape[1] - x_pad, w + 2 * padding)
        h_pad = min(frame.shape[0] - y_pad, h + 2 * padding)
        
        face_roi = frame[y_pad:y_pad+h_pad, x_pad:x_pad+w_pad]
        
        if face_roi.size > 0:
            avg_v = get_dominant_skin_tone(face_roi)
            tone = classify_tone(avg_v)
            
            # Stabilize tone detection
            tone_history.append(avg_v)
            if len(tone_history) > 10:
                tone_history.pop(0)
            
            stable_avg_v = np.mean(tone_history)
            stable_tone = classify_tone(stable_avg_v)

            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 3)
            
            # Display skin tone information
            cv2.putText(frame, f"Skin Tone: {stable_tone}", (x, y-40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"Brightness: {int(stable_avg_v)}", (x, y-15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    # Display color suggestions in top-right corner (CHANGED POSITION)
    if stable_tone:
        suggested_colors = color_suggestions[stable_tone]
        
        # Position for color display in top-right corner
        start_x = frame.shape[1] - 250  # Right side with margin
        start_y = 30
        
        # Title
        cv2.putText(frame, "Suggested Colors:", (start_x, start_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Display color swatches and names
        for i, color in enumerate(suggested_colors):
            color_bgr = get_color_rgb(color)
            
            # Position for each color item
            y_pos = start_y + 40 + (i * 40)
            
            # Draw color swatch
            cv2.rectangle(frame, (start_x, y_pos),
                          (start_x + 40, y_pos + 30), color_bgr, -1)
            cv2.rectangle(frame, (start_x, y_pos),
                          (start_x + 40, y_pos + 30), (255, 255, 255), 2)
            
            # Display color name
            cv2.putText(frame, color, (start_x + 50, y_pos + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Display instructions
    cv2.putText(frame, "Press 'q' to quit | 's' to save", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Display face count
    cv2.putText(frame, f"Faces detected: {len(faces)}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Live Color Analyzer - Improved", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        # Save screenshot
        cv2.imwrite(f"color_analyzer_{frame_count}.jpg", frame)
        print(f"Screenshot saved as color_analyzer_{frame_count}.jpg")
        frame_count += 1

cap.release()
cv2.destroyAllWindows()