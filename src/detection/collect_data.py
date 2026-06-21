# src/detection/collect_data.py

import cv2
import os

label = input("Enter Sign Label : ").upper()

save_dir = f"data/raw/{label}"

os.makedirs(save_dir, exist_ok=True)

cap = cv2.VideoCapture(0)

count = 0

while True:

    ret, frame = cap.read()

    cv2.putText(
        frame,
        f"Images: {count}",
        (10,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.imshow("Collecting Data", frame)

    key = cv2.waitKey(1)

    if key == ord("s"):

        path = os.path.join(save_dir, f"{count}.jpg")

        cv2.imwrite(path, frame)

        count += 1

        print(f"Saved {count}")

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()