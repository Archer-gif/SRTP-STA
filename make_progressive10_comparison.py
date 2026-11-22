from pathlib import Path

import cv2
import numpy as np


root = Path("/root/wan_srtp")
video_name = "A 3D model of a 1800s victorian house.-0.mp4"
rows = (
    ("full50 baseline", root / "evaluation/full/videos" / video_name),
    ("progressive-flex: 5 full steps (old)",
     root / "evaluation_flex/progressive/videos" / video_name),
    ("progressive-flex: 10 full steps (new)",
     root / "evaluation_progressive10/progressive/videos" / video_name),
    ("STA reference: 12 full steps",
     root / "evaluation/sta/videos" / video_name),
)
samples = (0, 20, 40, 60, 80)
cell_width, cell_height = 416, 264
header = 30
sheet = np.full((len(rows) * cell_height, len(samples) * cell_width, 3),
                255, dtype=np.uint8)

for row, (label, path) in enumerate(rows):
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise RuntimeError(f"cannot open {path}")
    for column, frame_number in enumerate(samples):
        video.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ok, frame = video.read()
        if not ok:
            raise RuntimeError(f"missing frame {frame_number} in {path}")
        image = cv2.resize(frame, (cell_width, cell_height - header),
                           interpolation=cv2.INTER_AREA)
        top, left = row * cell_height, column * cell_width
        sheet[top + header:top + cell_height, left:left + cell_width] = image
        cv2.putText(sheet, f"{label} | frame {frame_number}",
                    (left + 6, top + 21), cv2.FONT_HERSHEY_SIMPLEX,
                    0.53, (0, 0, 0), 1, cv2.LINE_AA)
    video.release()

output = root / "evaluation_progressive10/progressive10_comparison.png"
if not cv2.imwrite(str(output), sheet):
    raise RuntimeError(f"failed to write {output}")
print(output)
