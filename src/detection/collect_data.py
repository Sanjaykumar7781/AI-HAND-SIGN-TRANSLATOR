from __future__ import annotations

import os

import cv2

CONTROL_LABELS = {"space", "del", "nothing"}


def normalize_label(raw_label: str) -> str:
    """Match the project's dataset naming convention."""
    label = raw_label.strip()
    if label.lower() in CONTROL_LABELS:
        return label.lower()
    return label.upper()


def main() -> None:
    label = normalize_label(input("Enter Sign Label : "))
    if not label:
        print("No label provided.")
        return

    save_dir = f"data/raw/{label}"
    os.makedirs(save_dir, exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Could not read frame from webcam.")
                break

            cv2.putText(
                frame,
                f"Images: {count}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )

            cv2.imshow("Collecting Data", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("s"):
                path = os.path.join(save_dir, f"{count}.jpg")
                if cv2.imwrite(path, frame):
                    count += 1
                    print(f"Saved {count}")
                else:
                    print(f"Could not save image: {path}")

            elif key == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
