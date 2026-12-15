import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VIDEO_PATH = str(
    ROOT / "data" / "test_videos" / "Test_1.mp4"
)

cap = cv2.VideoCapture(VIDEO_PATH)
ok, frame = cap.read()
cap.release()

if not ok:
    raise RuntimeError("영상을 읽지 못했습니다.")

print("읽은 화면 크기:", frame.shape)

# 화면에 들어오도록 크기만 축소 — 방향은 변경하지 않음
height, width = frame.shape[:2]
scale = min(1.0, 800 / max(height, width))
preview = cv2.resize(
    frame,
    (round(width * scale), round(height * scale))
)

cv2.imshow("OpenCV input - press any key to close", preview)
cv2.waitKey(0)
cv2.destroyAllWindows()