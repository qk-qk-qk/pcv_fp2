import cv2
import numpy as np
import glob
import os

# ================= KONFIGURASI =================
MODE = "calibrate"          # Ubah ke "capture" jika ingin ambil foto ulang, atau "calibrate" untuk langsung kalibrasi
CAM_ID_LEFT = 1             # Sesuaikan indeks USB kamera kiri
CAM_ID_RIGHT = 2            # Sesuaikan indeks USB kamera kanan
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

CHESSBOARD_SIZE = (9, 6)    # Jumlah inner corners (9x6 kotak -> 8x5 sudut dalam)
SQUARE_SIZE_CM = 2.5        # Ubah sesuai ukuran sisi 1 kotak chessboard Anda (cm)
SAVE_DIR = "calib_images"
MAX_SINGLE_ERR = 1.0        # Batas maksimal error per foto (px), di atas ini otomatis dibuang
# ===============================================


def capture_calibration_images():
    os.makedirs(SAVE_DIR, exist_ok=True)
    cap_l = cv2.VideoCapture(CAM_ID_LEFT, cv2.CAP_DSHOW)
    cap_r = cv2.VideoCapture(CAM_ID_RIGHT, cv2.CAP_DSHOW)

    for cap in (cap_l, cap_r):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap_l.isOpened() or not cap_r.isOpened():
        print("[ERROR] Gagal membuka salah satu atau kedua kamera. Cek CAM_ID_LEFT / CAM_ID_RIGHT.")
        return

    count = 0
    print("=== MODE CAPTURE KALIBRASI ===")
    print("[SPACE] : Ambil pasangan gambar (pastikan papan diam & kotak hijau terdeteksi)")
    print("[Q]     : Selesai & lanjut proses kalibrasi")

    while True:
        ret_l, frame_l = cap_l.read()
        ret_r, frame_r = cap_r.read()
        if not ret_l or not ret_r:
            break

        frame_l = cv2.resize(frame_l, (FRAME_WIDTH, FRAME_HEIGHT))
        frame_r = cv2.resize(frame_r, (FRAME_WIDTH, FRAME_HEIGHT))

        gray_l = cv2.cvtColor(frame_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(frame_r, cv2.COLOR_BGR2GRAY)

        found_l, corners_l = cv2.findChessboardCorners(gray_l, CHESSBOARD_SIZE, None)
        found_r, corners_r = cv2.findChessboardCorners(gray_r, CHESSBOARD_SIZE, None)

        vis_l = frame_l.copy()
        vis_r = frame_r.copy()
        if found_l:
            cv2.drawChessboardCorners(vis_l, CHESSBOARD_SIZE, corners_l, found_l)
        if found_r:
            cv2.drawChessboardCorners(vis_r, CHESSBOARD_SIZE, corners_r, found_r)

        preview = np.hstack((vis_l, vis_r))
        status_col = (0, 255, 0) if (found_l and found_r) else (0, 0, 255)
        cv2.putText(preview, f"Tersimpan: {count} | Status: {'SIAP [SPACE]' if (found_l and found_r) else 'Papan Belum Terbaca'}",
                    (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, status_col, 2)

        cv2.imshow("Capture Kalibrasi Stereo (Kiri | Kanan)", preview)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(' ') and found_l and found_r:
            cv2.imwrite(f"{SAVE_DIR}/left_{count:02d}.png", frame_l)
            cv2.imwrite(f"{SAVE_DIR}/right_{count:02d}.png", frame_r)
            print(f"[TERSIMPAN] Pasangan ke-{count:02d}")
            count += 1
        elif key == ord('q'):
            break

    cap_l.release()
    cap_r.release()
    cv2.destroyAllWindows()


def normalize_corners(corners, cols, rows):
    """Memastikan urutan sudut chessboard selalu dari kiri-atas ke kanan-bawah."""
    pts = corners.reshape(rows, cols, 2)
    # Cek arah mendatar (kiri ke kanan)
    if pts[0, 0, 0] > pts[0, -1, 0]:
        pts = pts[:, ::-1, :]
    # Cek arah vertikal (atas ke bawah)
    if pts[0, 0, 1] > pts[-1, 0, 1]:
        pts = pts[::-1, :, :]
    return pts.reshape(-1, 1, 2).astype(np.float32)


def run_stereo_calibration():
    # Dukung ekstensi .png maupun .jpg
    images_l = sorted(glob.glob(f"{SAVE_DIR}/right_*.png") + glob.glob(f"{SAVE_DIR}/right_*.jpg"))
    images_r = sorted(glob.glob(f"{SAVE_DIR}/left_*.png") + glob.glob(f"{SAVE_DIR}/left_*.jpg"))

    if len(images_l) == 0 or len(images_l) != len(images_r):
        print(f"[ERROR] Jumlah gambar kiri ({len(images_l)}) dan kanan ({len(images_r)}) tidak cocok atau kosong.")
        return

    cols, rows = CHESSBOARD_SIZE
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * SQUARE_SIZE_CM

    objpoints, imgpoints_l, imgpoints_r, valid_names = [], [], [], []
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    img_shape = (FRAME_WIDTH, FRAME_HEIGHT)

    print(f"[INFO] Memeriksa {len(images_l)} pasangan gambar kalibrasi...")

    for img_l_path, img_r_path in zip(images_l, images_r):
        img_l = cv2.resize(cv2.imread(img_l_path), img_shape)
        img_r = cv2.resize(cv2.imread(img_r_path), img_shape)

        gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)

        ret_l, corners_l = cv2.findChessboardCorners(gray_l, CHESSBOARD_SIZE, None)
        ret_r, corners_r = cv2.findChessboardCorners(gray_r, CHESSBOARD_SIZE, None)

        if ret_l and ret_r:
            c_l = cv2.cornerSubPix(gray_l, corners_l, (11, 11), (-1, -1), criteria)
            c_r = cv2.cornerSubPix(gray_r, corners_r, (11, 11), (-1, -1), criteria)

            c_l = normalize_corners(c_l, cols, rows)
            c_r = normalize_corners(c_r, cols, rows)

            pts_l = c_l.reshape(-1, 2)
            pts_r = c_r.reshape(-1, 2)

            # Filter 1: Perbedaan ketinggian vertikal (mencegah frame tidak sinkron)
            diff_y = np.mean(np.abs(pts_l[:, 1] - pts_r[:, 1]))
            # Filter 2: Disparity horizontal wajar (kamera kiri melihat objek lebih ke kanan dibanding kamera kanan)
            disp_x = np.mean(pts_l[:, 0] - pts_r[:, 0])

            if diff_y > 65 or disp_x < -40:
                print(f"[SKIP] Outlier geometris ({os.path.basename(img_l_path)}): diff_y={diff_y:.1f}, disp_x={disp_x:.1f}")
                continue

            objpoints.append(objp)
            imgpoints_l.append(c_l)
            imgpoints_r.append(c_r)
            valid_names.append(os.path.basename(img_l_path))

    if len(objpoints) < 6:
        print(f"[ERROR] Pasangan valid terlalu sedikit ({len(objpoints)}). Ambil minimal 12-15 foto dengan papan jelas.")
        return

    w, h = img_shape
    init_mtx = np.array([
        [600.0,   0.0, w / 2.0],
        [  0.0, 600.0, h / 2.0],
        [  0.0,   0.0,     1.0]
    ], dtype=np.float64)

    # Kunci rasio piksel 1:1 (tidak gepeng) dan pusat optik stabil
    calib_flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS |
        cv2.CALIB_FIX_ASPECT_RATIO |
        cv2.CALIB_FIX_PRINCIPAL_POINT |
        cv2.CALIB_FIX_K3 |
        cv2.CALIB_ZERO_TANGENT_DIST
    )

    # Tahap 1: Kalibrasi awal untuk mendeteksi dan membuang foto outlier
    _, mtx_l, dist_l, rvecs_l, tvecs_l = cv2.calibrateCamera(
        objpoints, imgpoints_l, img_shape, init_mtx.copy(), None, flags=calib_flags
    )
    _, mtx_r, dist_r, rvecs_r, tvecs_r = cv2.calibrateCamera(
        objpoints, imgpoints_r, img_shape, init_mtx.copy(), None, flags=calib_flags
    )

    clean_obj, clean_l, clean_r, clean_names = [], [], [], []
    for i in range(len(objpoints)):
        proj_l, _ = cv2.projectPoints(objpoints[i], rvecs_l[i], tvecs_l[i], mtx_l, dist_l)
        proj_r, _ = cv2.projectPoints(objpoints[i], rvecs_r[i], tvecs_r[i], mtx_r, dist_r)
        err_l = cv2.norm(imgpoints_l[i], proj_l, cv2.NORM_L2) / len(proj_l)
        err_r = cv2.norm(imgpoints_r[i], proj_r, cv2.NORM_L2) / len(proj_r)

        if err_l <= MAX_SINGLE_ERR and err_r <= MAX_SINGLE_ERR:
            clean_obj.append(objpoints[i])
            clean_l.append(imgpoints_l[i])
            clean_r.append(imgpoints_r[i])
            clean_names.append(valid_names[i])
        else:
            print(f"[FILTER] Buang {valid_names[i]} (err_L={err_l:.2f} px, err_R={err_r:.2f} px)")

    if len(clean_obj) >= 6:
        objpoints, imgpoints_l, imgpoints_r, valid_names = clean_obj, clean_l, clean_r, clean_names

    # Tahap 2: Kalibrasi final hanya dengan data bersih (inliers)
    ret_l, mtx_l, dist_l, _, _ = cv2.calibrateCamera(
        objpoints, imgpoints_l, img_shape, init_mtx.copy(), None, flags=calib_flags
    )
    ret_r, mtx_r, dist_r, _, _ = cv2.calibrateCamera(
        objpoints, imgpoints_r, img_shape, init_mtx.copy(), None, flags=calib_flags
    )

    stereo_flags = cv2.CALIB_FIX_INTRINSIC
    stereo_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)
    ret_s, mtx_l, dist_l, mtx_r, dist_r, R, T, E, F = cv2.stereoCalibrate(
        objpoints, imgpoints_l, imgpoints_r,
        mtx_l, dist_l, mtx_r, dist_r, img_shape,
        criteria=stereo_criteria, flags=stereo_flags
    )

    # Otomatis tukar Kiri & Kanan jika urutan kamera fisik terbalik (T[0] > 0)
    swapped = False
    if T[0, 0] > 0:
        print("[INFO] Posisi kamera Kiri & Kanan terdeteksi tertukar -> Menukar otomatis...")
        swapped = True
        imgpoints_l, imgpoints_r = imgpoints_r, imgpoints_l
        mtx_l, mtx_r = mtx_r, mtx_l
        dist_l, dist_r = dist_r, dist_l
        ret_l, ret_r = ret_r, ret_l

        ret_s, mtx_l, dist_l, mtx_r, dist_r, R, T, E, F = cv2.stereoCalibrate(
            objpoints, imgpoints_l, imgpoints_r,
            mtx_l, dist_l, mtx_r, dist_r, img_shape,
            criteria=stereo_criteria, flags=stereo_flags
        )

    # Hilangkan komponen Tz semu agar stereoRectify tidak memutar kamera ke dinding samping
    baseline_cm = float(np.linalg.norm(T))
    T_rect = np.array([[-baseline_cm], [0.0], [0.0]], dtype=np.float64)

    R1, R2, P1, P2, Q, roi_l, roi_r = cv2.stereoRectify(
        mtx_l, dist_l, mtx_r, dist_r, img_shape, R, T_rect,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0.2
    )

    map_l1, map_l2 = cv2.initUndistortRectifyMap(mtx_l, dist_l, R1, P1, img_shape, cv2.CV_16SC2)
    map_r1, map_r2 = cv2.initUndistortRectifyMap(mtx_r, dist_r, R2, P2, img_shape, cv2.CV_16SC2)

    print("\n================ HASIL KALIBRASI STEREO ================")
    print(f"Pasangan Foto Terpakai    : {len(objpoints)} pasang (Swapped: {swapped})")
    print(f"Reprojection Error Kiri   : {ret_l:.4f} px")
    print(f"Reprojection Error Kanan  : {ret_r:.4f} px")
    print(f"Stereo Reprojection Error : {ret_s:.4f} px")
    print(f"Baseline (jarak kamera)   : {baseline_cm:.2f} cm")
    print(f"Focal Length (fx)         : {P1[0, 0]:.2f} px")
    print("=========================================================")

    np.savez(
        "stereo_calib_params.npz",
        mtx_l=mtx_l, dist_l=dist_l, mtx_r=mtx_r, dist_r=dist_r,
        R=R, T=T_rect, R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
        map_l1=map_l1, map_l2=map_l2, map_r1=map_r1, map_r2=map_r2,
        img_shape=np.array(img_shape), baseline_cm=baseline_cm
    )
    print("[SUKSES] Parameter tersimpan di 'stereo_calib_params.npz'.")

    sample_name = valid_names[-1]
    path_l = f"{SAVE_DIR}/{sample_name.replace('left_', 'right_')}" if swapped else f"{SAVE_DIR}/{sample_name}"
    path_r = f"{SAVE_DIR}/{sample_name}" if swapped else f"{SAVE_DIR}/{sample_name.replace('left_', 'right_')}"

    sample_l = cv2.resize(cv2.imread(path_l), img_shape)
    sample_r = cv2.resize(cv2.imread(path_r), img_shape)

    rect_l = cv2.remap(sample_l, map_l1, map_l2, cv2.INTER_LINEAR)
    rect_r = cv2.remap(sample_r, map_r1, map_r2, cv2.INTER_LINEAR)

    vis_rect = np.hstack((rect_l, rect_r))
    for y in range(40, vis_rect.shape[0], 40):
        cv2.line(vis_rect, (0, y), (vis_rect.shape[1], y), (0, 255, 0), 1)

    cv2.imwrite("verifikasi_rectification.png", vis_rect)
    cv2.imshow("Verifikasi Rectification (Titik sama harus sejajar garis hijau)", vis_rect)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if MODE == "capture":
        capture_calibration_images()
    run_stereo_calibration()