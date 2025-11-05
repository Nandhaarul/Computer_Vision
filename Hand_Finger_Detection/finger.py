import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands()

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
            fingers = []
            lmList = []
            for id, lm in enumerate(handLms.landmark):
                h, w, _ = frame.shape
                lmList.append((int(lm.x * w), int(lm.y * h)))
            tipIds = [4, 8, 12, 16, 20]

            if lmList:
                # Thumb
                fingers.append(1 if lmList[tipIds[0]][0] > lmList[tipIds[0]-1][0] else 0)
                # Other fingers
                for id in range(1, 5):
                    fingers.append(1 if lmList[tipIds[id]][1] < lmList[tipIds[id]-2][1] else 0)

                totalFingers = fingers.count(1)
                cv2.putText(frame, f'Fingers: {totalFingers}', (30, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Finger Counter", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
