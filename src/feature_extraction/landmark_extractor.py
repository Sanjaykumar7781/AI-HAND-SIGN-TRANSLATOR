import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
)

def extract_landmarks(image_path):

    try:

        image = cv2.imread(image_path)

        if image is None:
            print(f"Could not read: {image_path}")
            return None

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        result = hands.process(rgb)

        if result.multi_hand_landmarks:

            hand = result.multi_hand_landmarks[0]

            features = []

            for lm in hand.landmark:

                features.append(lm.x )
                features.append(lm.y )

            return features

        return None

    except Exception as e:

        print(f"Error processing {image_path}: {e}")
        return None