
import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Hands once globally
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# Predefine finger landmarks for efficiency
FINGER_TIPS = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky
FINGER_PIPS = [2, 6, 10, 14, 18]  # Corresponding PIP joints

# Optimized finger counting function
def count_fingers(landmarks):
    count = 0
    for tip, pip in zip(FINGER_TIPS, FINGER_PIPS):
        if tip == 4:  # Thumb: check x-coordinate
            count += landmarks[tip].x < landmarks[pip].x
        else:  # Other fingers: check y-coordinate
            count += landmarks[tip].y < landmarks[pip].y
    return count

# Main calculator function with improved efficiency
def hand_signal_calculator():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cv2.namedWindow('Hand Signal Calculator', cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty('Hand Signal Calculator', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    # Pre-allocate variables
    state = {'num1': None, 'num2': None, 'operation': None, 'result': None}
    instructions = (
        "Instructions:\n"
        "- Show 1-5 fingers for the first number.\n"
        "- Show a fist (0 fingers) for '+', or all 5 fingers for '-'.\n"
        "- Show 1-5 fingers for the second number.\n"
        "- Press 'c' to calculate, 'r' to reset, 'h' to quit."
    )
    print(instructions)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame.")
            break

        # Flip frame once
        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]
        roi_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process with MediaPipe
        results = hands.process(roi_rgb)

        # Process hand detection
        fingers = 0
        status = ""
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]  # Single hand assumption
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            fingers = count_fingers(hand_landmarks.landmark)

            # Simplified state machine
            if state['num1'] is None:
                if 1 <= fingers <= 5:
                    state['num1'] = fingers
                status = f"First number: {state['num1'] or 'Show 1-5 fingers'}"
            elif state['operation'] is None:
                if fingers == 0:
                    state['operation'] = '+'
                elif fingers == 5:
                    state['operation'] = '-'
                status = f"Operation: {state['operation'] or 'Show 0 (+) or 5 (-)'}"
            elif state['num2'] is None:
                if 1 <= fingers <= 5:
                    state['num2'] = fingers
                status = f"Second number: {state['num2'] or 'Show 1-5 fingers'}"
            else:
                status = f"{state['num1']} {state['operation']} {state['num2']} = {state['result'] or 'Press c'}"
        else:
            # Minimize redundant checks
            status = (
                f"First number: Waiting for hand" if state['num1'] is None else
                f"Operation: Waiting for hand" if state['operation'] is None else
                f"Second number: Waiting for hand" if state['num2'] is None else
                f"{state['num1']} {state['operation']} {state['num2']} = {state['result'] or 'Press c'}"
            )

        # Minimize text overlay calls
        cv2.putText(frame, f"Fingers: {fingers}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.putText(frame, status, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        cv2.imshow('Hand Signal Calculator', frame)

        # Handle key presses efficiently
        key = cv2.waitKey(1) & 0xFF
        if key == ord('c') and all(state[k] is not None for k in ['num1', 'operation', 'num2']):
            state['result'] = state['num1'] + state['num2'] if state['operation'] == '+' else state['num1'] - state['num2']
        elif key == ord('r'):
            state.update({'num1': None, 'num2': None, 'operation': None, 'result': None})
        elif key == ord('h'):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    hands.close()

if __name__ == "__main__":
    hand_signal_calculator()
