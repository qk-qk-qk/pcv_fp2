import cv2
import numpy as np

# ================= KONFIGURASI =================
VIDEO_PATH = "video_stereo_subjek.mp4"
IS_SIDE_BY_SIDE = True
VIDEO_PATH_RIGHT = "video_kanan.mp4"
SWAP_VIDEO_LR = True        # True karena pada video Anda, sisi kiri adalah kamera kanan & sebaliknya
# ===============================================

calib = np.load("stereo_calib_params.npz")
map_l1, map_l2 = calib["map_l1"], calib["map_l2"]
map_r1, map_r2 = calib["map_r1"], calib["map_r2"]
Q = calib["Q"]
calib_h, calib_w = map_l1.shape[:2]

window_size = 7
min_disp = 0
num_disp = 16 * 8           # 128 px: optimal untuk jarak ~80 cm hingga 500 cm
stereo = cv2.StereoSGBM_create(
    minDisparity=min_disp,
    numDisparities=num_disp,
    blockSize=window_size,
    P1=8 * 3 * window_size ** 2,
    P2=32 * 3 * window_size ** 2,
    disp12MaxDiff=1,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=32,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
)

modes = {
    1: {"name": "Tinggi Subjek (Orang)", "points": [], "result": None, "dist_z": None, "color": (0, 255, 0)},
    2: {"name": "Panjang Objek",         "points": [], "result": None, "dist_z": None, "color": (255, 200, 0)},
    3: {"name": "Lebar Objek",           "points": [], "result": None, "dist_z": None, "color": (0, 165, 255)},
    4: {"name": "Tinggi Objek",          "points": [], "result": None, "dist_z": None, "color": (255, 0, 255)},
}
current_mode = 1
points_3d_map = None


def get_robust_3d_point(x, y, points_3d, patch_radius=5):
    h, w, _ = points_3d.shape
    x_min, x_max = max(0, x - patch_radius), min(w, x + patch_radius + 1)
    y_min, y_max = max(0, y - patch_radius), min(h, y + patch_radius + 1)

    patch = points_3d[y_min:y_max, x_min:x_max].reshape(-1, 3)
    valid = patch[np.isfinite(patch).all(axis=1)]
    valid = valid[(valid[:, 2] > 30) & (valid[:, 2] < 800)]

    if len(valid) == 0:
        return None
    return np.median(valid, axis=0)


def mouse_callback(event, x, y, flags, param):
    global points_3d_map
    if event == cv2.EVENT_LBUTTONDOWN and points_3d_map is not None:
        m = modes[current_mode]
        if len(m["points"]) >= 2:
            m["points"] = []
            m["result"] = None
            m["dist_z"] = None

        pt_3d = get_robust_3d_point(x, y, points_3d_map)
        if pt_3d is not None:
            m["points"].append(((x, y), pt_3d))
            print(f"[{m['name']}] Titik {len(m['points'])}: pixel=({x},{y}), 3D=({pt_3d[0]:.1f}, {pt_3d[1]:.1f}, Z={pt_3d[2]:.1f} cm)")

            if len(m["points"]) == 2:
                p1_3d = m["points"][0][1]
                p2_3d = m["points"][1][1]
                ukuran_cm = float(np.linalg.norm(p2_3d - p1_3d))
                jarak_rata2 = float((p1_3d[2] + p2_3d[2]) / 2.0)
                m["result"] = ukuran_cm
                m["dist_z"] = jarak_rata2
                print(f"==> HASIL {m['name']}: {ukuran_cm:.2f} cm (Jarak dari kamera: {jarak_rata2:.2f} cm)")
        else:
            print("[PERINGATAN] Disparity tidak valid di titik ini. Klik sedikit digeser ke area bertekstur.")


def save_report(display_img, disp_img):
    cv2.imwrite("hasil_pengukuran.png", display_img)
    cv2.imwrite("hasil_disparity.png", disp_img)
    with open("hasil_pengukuran.txt", "w", encoding="utf-8") as f:
        f.write("=== LAPORAN PENGUKURAN STEREO VISION ===\n")
        for mode_id, m in modes.items():
            if m["result"] is not None:
                f.write(f"[{mode_id}] {m['name']}: {m['result']:.2f} cm (Jarak Z: {m['dist_z']:.2f} cm)\n")
            else:
                f.write(f"[{mode_id}] {m['name']}: Belum diukur\n")
    print("[TERSIMPAN] 'hasil_pengukuran.png', 'hasil_disparity.png', & 'hasil_pengukuran.txt'")


def main():
    global current_mode, points_3d_map, SWAP_VIDEO_LR

    cap_l = cv2.VideoCapture(VIDEO_PATH)
    cap_r = None if IS_SIDE_BY_SIDE else cv2.VideoCapture(VIDEO_PATH_RIGHT)

    if not cap_l.isOpened():
        print(f"[ERROR] File video '{VIDEO_PATH}' tidak ditemukan.")
        return

    # Kunci rasio jendela 4:3 (800x600) agar video 640x480 tidak pernah gepeng
    cv2.namedWindow("Pengukuran Stereo Video", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Pengukuran Stereo Video", 800, 600)
    cv2.setMouseCallback("Pengukuran Stereo Video", mouse_callback)

    cv2.namedWindow("Disparity Map", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Disparity Map", 640, 480)

    paused = False
    raw_l, raw_r = None, None

    print("=== KONTROL PROGRAM ===")
    print("[SPACE] : Pause / Play video")
    print("[1]     : Mode Ukur Tinggi Subjek (Orang)")
    print("[2]     : Mode Ukur Panjang Objek")
    print("[3]     : Mode Ukur Lebar Objek")
    print("[4]     : Mode Ukur Tinggi Objek")
    print("[X]     : Tukar Kamera Kiri/Kanan (jika disparity kosong)")
    print("[C]     : Hapus titik pada mode aktif")
    print("[S]     : Simpan gambar hasil & laporan teks")
    print("[Q]     : Keluar")

    while True:
        if not paused:
            ret_l, frame_l = cap_l.read()
            if not ret_l:
                cap_l.set(cv2.CAP_PROP_POS_FRAMES, 0)
                if cap_r:
                    cap_r.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            if IS_SIDE_BY_SIDE:
                _, w, _ = frame_l.shape
                raw_l = frame_l[:, :w // 2]
                raw_r = frame_l[:, w // 2:]
            else:
                ret_r, frame_r = cap_r.read()
                if not ret_r:
                    cap_l.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    cap_r.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                raw_l = frame_l
                raw_r = frame_r

        # Terapkan urutan L/R sesuai status SWAP_VIDEO_LR
        if SWAP_VIDEO_LR:
            frame_l_curr, frame_r_curr = raw_r, raw_l
        else:
            frame_l_curr, frame_r_curr = raw_l, raw_r

        frame_l_curr = cv2.resize(frame_l_curr, (calib_w, calib_h))
        frame_r_curr = cv2.resize(frame_r_curr, (calib_w, calib_h))

        rect_l = cv2.remap(frame_l_curr, map_l1, map_l2, cv2.INTER_LINEAR)
        rect_r = cv2.remap(frame_r_curr, map_r1, map_r2, cv2.INTER_LINEAR)

        gray_l = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)

        disparity = stereo.compute(gray_l, gray_r).astype(np.float32) / 16.0
        disparity = cv2.medianBlur(disparity, 5)

        points_3d_map = cv2.reprojectImageTo3D(disparity, Q)

        disp_vis = np.clip(disparity, 0, num_disp)
        disp_vis = (disp_vis / num_disp * 255).astype(np.uint8)
        disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)

        display = rect_l.copy()
        for mode_id, m in modes.items():
            pts = m["points"]
            col = m["color"]
            for px, p3d in pts:
                cv2.circle(display, px, 5, col, -1)
                cv2.putText(display, f"Z:{p3d[2]:.0f}cm", (px[0] + 8, px[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 2)
            if len(pts) == 2:
                cv2.line(display, pts[0][0], pts[1][0], col, 2)
                mid_x = (pts[0][0][0] + pts[1][0][0]) // 2
                mid_y = (pts[0][0][1] + pts[1][0][1]) // 2
                cv2.putText(display, f"{m['result']:.1f} cm", (mid_x, mid_y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)

        # Panel HUD transparan di pojok kiri atas
        overlay = display.copy()
        cv2.rectangle(overlay, (8, 8), (445, 175), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.65, display, 0.35, 0, display)

        status_txt = "PAUSED (Klik 2 Titik)" if paused else "PLAYING (SPACE: Pause)"
        cv2.putText(display, f"Status: {status_txt} | Swap[X]: {'ON' if SWAP_VIDEO_LR else 'OFF'}",
                    (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(display, f"Mode [{current_mode}]: {modes[current_mode]['name']}",
                    (16, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, modes[current_mode]["color"], 2)

        y_offset = 82
        for mode_id, m in modes.items():
            res_str = f"{m['result']:.2f} cm (Z: {m['dist_z']:.1f} cm)" if m["result"] else "-"
            cv2.putText(display, f"[{mode_id}] {m['name']}: {res_str}", (16, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, m["color"], 1)
            y_offset += 22

        cv2.imshow("Pengukuran Stereo Video", display)
        cv2.imshow("Disparity Map", disp_color)

        key = cv2.waitKey(30 if not paused else 50) & 0xFF
        if key == ord(' '):
            paused = not paused
        elif key in [ord('1'), ord('2'), ord('3'), ord('4')]:
            current_mode = int(chr(key))
        elif key == ord('x'):
            SWAP_VIDEO_LR = not SWAP_VIDEO_LR
            print(f"[INFO] SWAP_VIDEO_LR diubah menjadi: {SWAP_VIDEO_LR}")
        elif key == ord('c'):
            modes[current_mode]["points"] = []
            modes[current_mode]["result"] = None
            modes[current_mode]["dist_z"] = None
        elif key == ord('s'):
            save_report(display, disp_color)
        elif key == ord('q'):
            break

    cap_l.release()
    if cap_r:
        cap_r.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()