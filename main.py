"""
Real-time Hand Finger Counter
Detects hands using webcam and counts fingers (0-5).
Press 'q' to quit.
"""

import cv2
import time
from hand_detector import HandDetector


def main():
    """
    Main function to run the hand finger counting application.
    """
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Check if webcam opened successfully
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    # Initialize hand detector
    detector = HandDetector(max_hands=1, detection_confidence=0.7, tracking_confidence=0.5)

    # Variables for FPS calculation
    prev_time = 0

    print("Hand Finger Counter Started!")
    print("Press 'q' to quit.")

    while True:
        # Read frame from webcam
        success, img = cap.read()
        if not success:
            print("Error: Could not read frame from webcam.")
            break

        # Flip image horizontally for mirror effect (more intuitive)
        img = cv2.flip(img, 1)

        # Detect hands and draw landmarks
        img = detector.find_hands(img, draw=True)

        # Get landmark positions and bounding box
        lm_list, bbox = detector.find_position(img, hand_no=0)

        # Count fingers
        finger_count = 0
        if lm_list:
            finger_count = detector.count_fingers(lm_list)
            # Draw bounding box with finger count
            img = detector.draw_bounding_box(img, bbox, finger_count)

        # Calculate FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time

        # Display FPS on screen
        cv2.putText(img, f'FPS: {int(fps)}', (10, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)

        # Display large finger count in the center-top of the screen
        h, w, c = img.shape
        display_text = f'{finger_count}'
        
        # Get text size for centering
        text_size = cv2.getTextSize(display_text, cv2.FONT_HERSHEY_SIMPLEX, 3, 5)[0]
        text_x = (w - text_size[0]) // 2
        text_y = 100
        
        # Draw text with background for better visibility
        # Background rectangle
        cv2.rectangle(img, 
                     (text_x - 20, text_y - text_size[1] - 20), 
                     (text_x + text_size[0] + 20, text_y + 20),
                     (0, 0, 0), -1)
        # Text
        cv2.putText(img, display_text, (text_x, text_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 5)

        # Display status message if no hand detected
        if not lm_list:
            cv2.putText(img, 'No hand detected', (w // 2 - 150, h // 2),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Show the image
        cv2.imshow('Hand Finger Counter', img)

        # Check for 'q' key press to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Exiting...")
            break

    # Cleanup
    detector.close()
    cap.release()
    cv2.destroyAllWindows()
    print("Application closed successfully.")


if __name__ == "__main__":
    main()

