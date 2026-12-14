import cv2
from src.predict import load_cnn, predict_bgr

def main():
    model, device = load_cnn()
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam. Check Windows camera permissions or try camera index 1.")
    print("Webcam started. Press Q to quit.")
    frame_id, current = 0, ("Detecting...", 0.0, None)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_id += 1
        if frame_id % 4 == 0:
            try:
                label, score, _, _, box = predict_bgr(frame, model, device, True)
                current = (label, score, box)
            except Exception as exc:
                print("Prediction warning:", exc)
        label, score, box = current
        if box:
            x,y,w,h = box
            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,220,100), 2)
            cv2.putText(frame, f"{label.upper()} {score*100:.0f}%", (x, max(25,y-10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,220,100), 2)
        else:
            cv2.putText(frame, "Show a face to camera", (20,35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,220,100), 2)
        cv2.imshow("Smart Facial Expression Recognition | Q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
