# scripts/download_and_extract.py

import os
import sys
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp
from tqdm import tqdm
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose
pose_model = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def download_youtube(url):
    yt = YouTube(url)
    name = re.sub(r'[<>:"/\\|?*]', '_', yt.title)  # Windows 금지 문자 전부 치환
    name = re.sub(r'\s+', '_', name).strip('._')   # 공백 → _ , 앞뒤 . _ 제거
    #name = yt.title.replace(" ", "_").replace("/", "_")
    filepath = f"{RAW_VIDEO_DIR}/{name}.mp4"
    yt.streams.filter(file_extension='mp4').first().download(
        output_path=RAW_VIDEO_DIR,
        filename=f"{name}.mp4"
    )
    print(f"🎬 Downloaded → {filepath}")
    return filepath, name


def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data"):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose_rows = []

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()

    df = pd.DataFrame(pose_rows)

    # extract local positions from pelvis


    out_path = f"{dir_path}/{name}.npz"
    np.savez(out_path, data=df.to_numpy())
    print(f"📌 Saved 3D keypoints → {out_path}")

# def main():
#     url_list=["https://www.youtube.com/shorts/P-B6ZafVbEk?feature=share"]
#     for url in url_list:
#         video_path, name = download_youtube(url)
#         extract_3d_keypoints(video_path, RAW_KEYPOINT_DIR, name)
#         # Optional : Diverse Types of Data

# if __name__ == "__main__":
#     main()

def main():
    # 악기별로 유튜브 링크 또는 편집한 영상 파일 이름 입력
    # 편집한 영상은 data/raw_videos 폴더에 넣어두기
    videos = {
        "guitar": ["Guitar_1.mp4",
                   "Guitar_2.mp4",
                   "Guitar_3.mp4",
                   "Guitar_4.mp4"
        ],
        "violin": ["Violin_1.mp4",
                   "Violin_2.mp4",
                   "Violin_3.mp4",
                   "Violin_4.mp4"
        ],
        "piano": [
                "Piano_1.mp4",
                "Piano_2.mp4",
                "Piano_3.mp4"

 
        ],
    }

    for label, sources in videos.items():
        # 악기별 키포인트 저장 폴더
        output_dir = os.path.join(RAW_KEYPOINT_DIR, label)
        os.makedirs(output_dir, exist_ok=True)

        for source in sources:
            try:
                if source.startswith(("https://", "http://")):
                    # 링크: 다운로드한 영상 제목을 이름으로 사용
                    video_path, name = download_youtube(source)
                else:
                    # 파일: 기존 파일 이름 그대로 사용
                    video_path = os.path.join(RAW_VIDEO_DIR, source)
                    name = os.path.splitext(
                        os.path.basename(video_path)
                    )[0]

                if not os.path.isfile(video_path):
                    raise FileNotFoundError(
                        f"영상 파일이 없습니다: {video_path}"
                    )

                print(f"\n처리 중: {label} / {name}")

                extract_3d_keypoints(
                    video_path,
                    output_dir,
                    name
                )

            except Exception as error:
                print(f"\n실패: {source}")
                print(error)
                continue

    print("\n전체 처리 완료")


if __name__ == "__main__":
    main()