import cv2
import numpy as np

CAM_ID_LEFT = 0
CAM_ID_RIGHT = 1
OUTPUT_VIDEO = "video_stereo_subjek.mp4"
FPS = 30.0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

cap_l = cv2.VideoCapture(CAM_ID_LEFT, cv2.CAP_DSHOW)
cap_r = cv2.VideoCapture(CAM_ID_RIGHT, cv2.CAP_DSHOW)

for cap in (cap_l, cap_r):
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

if not cap_l.isOpened() or not cap_r.isOpened():
    print("Gagal membuka salah satu kamera! Periksa kembali CAM_ID_LEFT dan CAM_ID_RIGHT.")
    exit()

out_size = (FRAME_WIDTH * 2, FRAME_HEIGHT)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, FPS, out_size)

recording = False
print("Tekan [R] untuk Mulai/Stop Rekam | Tekan [Q] untuk Keluar")

while True:
    ret_l, frame_l = cap_l.read()
    ret_r, frame_r = cap_r.read()

    if not ret_l or not ret_r:
        print("Gagal membaca frame dari kamera.")
        break

    combined = np.hstack((frame_l, frame_r))
    preview = combined.copy()

    if recording:
        out.write(combined)
        cv2.circle(preview, (30, 30), 10, (0, 0, 255), -1)
        cv2.putText(preview, "MEREKAM... (Tekan R untuk stop)", (50, 37),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        cv2.putText(preview, "STANDBY (Tekan R untuk mulai rekam)", (20, 37),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Rekam Video Stereo (Kiri | Kanan)", preview)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('r'):
        recording = not recording
        print("Status rekam:", "MULAI" if recording else "BERHENTI")
    elif key == ord('q'):
        break

cap_l.release()
cap_r.release()
out.release()
cv2.destroyAllWindows()
print(f"Video tersimpan sebagai '{OUTPUT_VIDEO}'")