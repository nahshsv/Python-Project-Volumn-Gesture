import cv2
import mediapipe as mp
import math
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
from ctypes import cast, POINTER


# ================= AUDIO SETUP =================

devices = AudioUtilities.GetSpeakers()
interface = devices.Activate(
    IAudioEndpointVolume._iid_,
    CLSCTX_ALL,
    None
)

volume = cast(interface, POINTER(IAudioEndpointVolume))

minVol, maxVol, _ = volume.GetVolumeRange()
lastVolume = volume.GetMasterVolumeLevel()


# ================= MEDIAPIPE =================

base_options = python.BaseOptions(
    model_asset_path="hand_landmarker.task"
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(options)


# ================= CAMERA =================

cap = cv2.VideoCapture(0)

# Define control box (x1, y1, x2, y2)
box_x1, box_y1 = 200, 100
box_x2, box_y2 = 450, 350


while True:

    success, img = cap.read()
    if not success:
        break

    h, w, _ = img.shape

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = detector.detect(mp_image)

    # Draw control box
    cv2.rectangle(img, (box_x1, box_y1), (box_x2, box_y2), (255, 255, 0), 3)
    cv2.putText(img, "CONTROL AREA",
                (box_x1, box_y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 0), 2)

    if result.hand_landmarks:

        hand = result.hand_landmarks[0]

        thumb = hand[4]
        index = hand[8]

        x1, y1 = int(thumb.x * w), int(thumb.y * h)
        x2, y2 = int(index.x * w), int(index.y * h)

        # Mid point
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        cv2.circle(img, (x1, y1), 10, (255, 0, 255), -1)
        cv2.circle(img, (x2, y2), 10, (255, 0, 255), -1)
        cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 3)
        cv2.circle(img, (cx, cy), 8, (0, 255, 255), -1)

        # Check if midpoint inside box
        if box_x1 < cx < box_x2 and box_y1 < cy < box_y2:

            cv2.putText(img, "ACTIVE",
                        (box_x1, box_y2 + 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2)

            length = math.hypot(x2 - x1, y2 - y1)

            vol = np.interp(length, [40, 250], [minVol, maxVol])

            lastVolume = vol
            volume.SetMasterVolumeLevel(lastVolume, None)

        else:
            cv2.putText(img, "OUTSIDE",
                        (box_x1, box_y2 + 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 255), 2)

    # Always draw volume bar
    volBar = np.interp(lastVolume, [minVol, maxVol], [400, 150])
    volPercent = np.interp(lastVolume, [minVol, maxVol], [0, 100])

    cv2.rectangle(img, (50, 150), (85, 400), (0, 255, 0), 3)
    cv2.rectangle(img, (50, int(volBar)), (85, 400), (0, 255, 0), -1)

    cv2.putText(img,
                f"{int(volPercent)} %",
                (40, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2)

    cv2.imshow("Volume Control", img)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()
