import cv2
import mediapipe as mp
import math


class HandDetector:
    """
    Hand detection class using MediaPipe Hands.
    Detects hand landmarks and counts extended fingers.
    """

    def __init__(self, mode=False, max_hands=1, detection_confidence=0.7, tracking_confidence=0.5):
        """
        Initialize the hand detector.
        
        Args:
            mode: If False, treats images as video stream (faster)
            max_hands: Maximum number of hands to detect
            detection_confidence: Minimum confidence for hand detection
            tracking_confidence: Minimum confidence for landmark tracking
        """
        self.mode = mode
        self.max_hands = max_hands
        self.detection_confidence = detection_confidence
        self.tracking_confidence = tracking_confidence

        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.max_hands,
            min_detection_confidence=self.detection_confidence,
            min_tracking_confidence=self.tracking_confidence
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        # Finger tip and PIP landmark IDs for MediaPipe
        # MediaPipe hand landmarks: 0=Wrist, 4=Thumb_tip, 8=Index_tip, etc.
        self.tip_ids = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky tips

    def find_hands(self, img, draw=True):
        """
        Detect hands in the image and optionally draw landmarks.
        
        Args:
            img: Input image (BGR format from OpenCV)
            draw: Whether to draw hand landmarks on the image
            
        Returns:
            img: Image with landmarks drawn (if draw=True)
        """
        # Convert BGR to RGB for MediaPipe
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(img_rgb)

        # Draw hand landmarks if detected
        if self.results.multi_hand_landmarks and draw:
            for hand_landmarks in self.results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    img,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style()
                )

        return img

    def find_position(self, img, hand_no=0):
        """
        Find landmark positions for a specific hand.
        
        Args:
            img: Input image
            hand_no: Which hand to get landmarks from (0 for first hand)
            
        Returns:
            lm_list: List of landmarks [id, x, y] in pixel coordinates
            bbox: Bounding box around the hand [xmin, ymin, xmax, ymax]
        """
        lm_list = []
        bbox = []

        if self.results.multi_hand_landmarks:
            if hand_no < len(self.results.multi_hand_landmarks):
                hand = self.results.multi_hand_landmarks[hand_no]
                
                x_list = []
                y_list = []
                
                h, w, c = img.shape
                for id, lm in enumerate(hand.landmark):
                    # Convert normalized coordinates to pixel coordinates
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    lm_list.append([id, cx, cy])
                    x_list.append(cx)
                    y_list.append(cy)

                # Calculate bounding box
                if x_list and y_list:
                    xmin, xmax = min(x_list), max(x_list)
                    ymin, ymax = min(y_list), max(y_list)
                    bbox = [xmin, ymin, xmax, ymax]

        return lm_list, bbox

    def count_fingers(self, lm_list):
        """
        Count the number of extended fingers (0-5).
        Uses improved algorithm based on finger segment lengths and angles.
        
        Args:
            lm_list: List of landmark positions from find_position()
            
        Returns:
            finger_count: Number of fingers up (0-5)
        """
        if len(lm_list) < 21:
            return 0

        fingers = []

        # Helper function to calculate distance between two points
        def get_distance(p1, p2):
            return math.sqrt((p1[1] - p2[1])**2 + (p1[2] - p2[2])**2)

        # Check thumb - uses distance comparison
        # Thumb is extended if tip is farther from MCP than IP joint is
        thumb_tip = lm_list[4]
        thumb_ip = lm_list[3]
        thumb_mcp = lm_list[2]
        
        # Also check distance from index finger MCP for better thumb detection
        index_mcp = lm_list[5]
        
        dist_thumb_tip_to_index_mcp = get_distance(thumb_tip, index_mcp)
        dist_thumb_ip_to_index_mcp = get_distance(thumb_ip, index_mcp)
        
        # Thumb is up if tip is farther from index MCP than IP joint
        if dist_thumb_tip_to_index_mcp > dist_thumb_ip_to_index_mcp:
            fingers.append(1)
        else:
            fingers.append(0)

        # Check other four fingers using improved method
        # Compare the distance from fingertip to MCP vs PIP to MCP
        # If tip-to-MCP distance > PIP-to-MCP distance, finger is extended
        finger_mcp_indices = [5, 9, 13, 17]  # MCP joints for index, middle, ring, pinky
        
        for i in range(4):
            tip_id = self.tip_ids[i + 1]  # Skip thumb (already processed)
            pip_id = tip_id - 2
            mcp_id = finger_mcp_indices[i]
            
            # Get the landmarks
            tip = lm_list[tip_id]
            pip = lm_list[pip_id]
            mcp = lm_list[mcp_id]
            
            # Calculate distances
            tip_to_mcp = get_distance(tip, mcp)
            pip_to_mcp = get_distance(pip, mcp)
            
            # Finger is extended if tip is farther from MCP than PIP
            # Use a threshold to account for slight bends
            if tip_to_mcp > pip_to_mcp * 1.0:
                fingers.append(1)
            else:
                fingers.append(0)

        return sum(fingers)

    def draw_bounding_box(self, img, bbox, finger_count):
        """
        Draw a bounding box around the detected hand with finger count.
        
        Args:
            img: Input image
            bbox: Bounding box coordinates [xmin, ymin, xmax, ymax]
            finger_count: Number of fingers detected
            
        Returns:
            img: Image with bounding box drawn
        """
        if bbox:
            xmin, ymin, xmax, ymax = bbox
            # Add padding to bounding box
            padding = 20
            xmin -= padding
            ymin -= padding
            xmax += padding
            ymax += padding
            
            # Draw rectangle
            cv2.rectangle(img, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
            
            # Draw finger count near the hand
            cv2.putText(img, f'Fingers: {finger_count}', (xmin, ymin - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        return img

    def close(self):
        """
        Release MediaPipe resources.
        """
        self.hands.close()

