import time
import os
import cv2
import numpy as np
# pyrefly: ignore [missing-import]
import pyorbbecsdk as ob


def fit_circle_from_points(pts):
    """使用最小二乘代數法擬合圓形：(x - a)^2 + (y - b)^2 = R^2"""
    if len(pts) < 5:
        return None
    x = pts[:, 0].astype(np.float64)
    y = pts[:, 1].astype(np.float64)
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x**2 + y**2
    try:
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        a = sol[0] / 2.0
        b_val = sol[1] / 2.0
        c = sol[2]
        r_sq = c + a**2 + b_val**2
        if r_sq <= 0:
            return None
        r = np.sqrt(r_sq)
        return (float(a), float(b_val), float(r))
    except Exception:
        return None


def fit_circle_from_roi(img, click_x, click_y, search_radius=None):
    """以點擊處為中心抓取局部 ROI，擬合外徑圓"""
    fh, fw = img.shape[:2]
    if search_radius is None:
        search_radius = int(fw * 0.25)

    x1 = max(0, int(click_x - search_radius))
    y1 = max(0, int(click_y - search_radius))
    x2 = min(fw, int(click_x + search_radius))
    y2 = min(fh, int(click_y + search_radius))

    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return None

    rh, rw = roi.shape[:2]
    local_cx = click_x - x1
    local_cy = click_y - y1

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
    blurred = cv2.GaussianBlur(gray, (7, 7), 1.5)

    med_val = np.median(blurred)
    lower_th = int(max(20, 0.55 * med_val))
    upper_th = int(min(235, 1.45 * med_val))
    edges = cv2.Canny(blurred, lower_th, upper_th)

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    edges_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k_close)

    res_scale = fw / 1280.0
    min_hull_area = max(300, int(2000 * (res_scale ** 2)))
    min_circle_r = max(12.0, 30.0 * res_scale)
    min_contour_pts = max(12, int(20 * res_scale))

    cnts, _ = cv2.findContours(edges_closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    candidate_circles = []

    for c in cnts:
        if len(c) < min_contour_pts:
            continue
        c_pts = c.reshape(-1, 2)
        hull = cv2.convexHull(c_pts)
        hull_area = cv2.contourArea(hull)
        if hull_area < min_hull_area:
            continue

        (ccx, ccy), cr = cv2.minEnclosingCircle(hull)
        if cr < min_circle_r:
            continue

        dist_c = np.hypot(ccx - local_cx, ccy - local_cy)
        if dist_c <= cr * 1.30:
            fit_res = fit_circle_from_points(hull.reshape(-1, 2))
            if fit_res is not None:
                fa, fb, fr = fit_res
                if abs(fr - cr) / max(1.0, cr) < 0.35:
                    candidate_circles.append((fa, fb, fr))
            candidate_circles.append((ccx, ccy, cr))

    if not candidate_circles:
        return None

    valid_circles = [c for c in candidate_circles if min_circle_r <= c[2] <= min(rw, rh) * 0.50]
    if not valid_circles:
        valid_circles = candidate_circles

    best_x, best_y, best_r = max(valid_circles, key=lambda item: item[2])
    return {
        "circle_center": (int(round(best_x + x1)), int(round(best_y + y1))),
        "circle_radius": float(best_r),
        "dia_px": float(best_r) * 2.0,
    }


def get_surface_z(depth_img, cx, cy, radius_roi=15, scale_unit=1.0):
    """在指定座標周圍抓取非零深度的中位數 (單位: mm)"""
    if depth_img is None:
        return None
    dh, dw = depth_img.shape[:2]
    x1 = max(0, int(cx - radius_roi))
    x2 = min(dw, int(cx + radius_roi) + 1)
    y1 = max(0, int(cy - radius_roi))
    y2 = min(dh, int(cy + radius_roi) + 1)

    roi = depth_img[y1:y2, x1:x2]
    valid_depths = roi[roi > 0]
    if len(valid_depths) < 3:
        return None
    return float(np.median(valid_depths)) * float(scale_unit)


def get_point_z(depth_img, u, v, scale_unit=1.0):
    """讀取單點附近有效深度 (mm)，先用小視窗避免邊緣混入背景"""
    if depth_img is None:
        return None
    z_mm = get_surface_z(depth_img, u, v, radius_roi=3, scale_unit=scale_unit)
    if z_mm is None:
        z_mm = get_surface_z(depth_img, u, v, radius_roi=7, scale_unit=scale_unit)
    if z_mm is None or z_mm <= 50:
        return None
    return z_mm


def pixel_to_3d(u, v, z_mm, camera_matrix, dist_coeffs=None):
    """將像素座標 (u, v) 與深度 z_mm 反投影為相機 3D 空間座標 (X, Y, Z) (mm)"""
    if dist_coeffs is not None:
        pt = np.array([[[float(u), float(v)]]], dtype=np.float64)
        undist = cv2.undistortPoints(pt, camera_matrix, dist_coeffs)
        xn, yn = float(undist[0, 0, 0]), float(undist[0, 0, 1])
    else:
        fx = camera_matrix[0, 0]
        fy = camera_matrix[1, 1]
        cx = camera_matrix[0, 2]
        cy = camera_matrix[1, 2]
        xn = (float(u) - cx) / fx
        yn = (float(v) - cy) / fy

    return np.array([xn * z_mm, yn * z_mm, float(z_mm)], dtype=np.float64)


def draw_label_box(img, text, anchor_x, anchor_y, color=(0, 255, 255), font_scale=0.55):
    """在影像邊界內繪製帶深色底框的標籤"""
    ih, iw = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1 if font_scale < 0.6 else 2
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad = 8
    bw = tw + pad * 2
    bh = th + baseline + pad * 2

    x1 = max(5, min(iw - bw - 5, int(anchor_x - bw // 2)))
    y1 = int(anchor_y - bh - 12)
    if y1 < 5:
        y1 = min(ih - bh - 5, int(anchor_y + 15))
    x2 = x1 + bw
    y2 = y1 + bh

    cv2.rectangle(img, (x1, y1), (x2, y2), (15, 15, 15), -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)
    cv2.putText(img, text, (x1 + pad, y2 - pad - baseline // 2), font, font_scale, color, thickness, cv2.LINE_AA)


def depth_to_colormap(depth_img, scale_unit=1.0, max_mm=1500.0):
    """將 16-bit 深度影像轉成可視化 JET 熱力圖（無效點顯示為深灰）"""
    if depth_img is None:
        return None
    depth_mm = depth_img.astype(np.float32) * float(scale_unit)
    valid = depth_mm > 0
    clipped = np.clip(depth_mm, 0.0, max_mm)
    norm = (255.0 * (1.0 - clipped / max_mm)).astype(np.uint8)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    colored[~valid] = (20, 20, 24)
    return colored


def set_laser_enabled(dev, enabled: bool):
    """開啟或關閉 Orbbec IR 雷射投射器"""
    write_perm = ob.OBPermissionType.PERMISSION_WRITE
    try:
        if dev.is_property_supported(ob.OBPropertyID.OB_PROP_LASER_CONTROL_INT, write_perm):
            dev.set_int_property(ob.OBPropertyID.OB_PROP_LASER_CONTROL_INT, 1 if enabled else 0)
            return True, f"IR 雷射 (LASER_CONTROL_INT) 已{'開啟' if enabled else '關閉'}"
        if dev.is_property_supported(ob.OBPropertyID.OB_PROP_LASER_BOOL, write_perm):
            dev.set_bool_property(ob.OBPropertyID.OB_PROP_LASER_BOOL, enabled)
            return True, f"IR 雷射 (LASER_BOOL) 已{'開啟' if enabled else '關閉'}"
        return False, "此裝置不支援寫入 IR 雷射開關屬性"
    except Exception as exc:
        return False, f"設定 IR 雷射狀態失敗: {exc}"


def start_video_recorder(output_dir: str, width: int, height: int, fps: float):
    """建立錄影 VideoWriter，回傳 (writer, output_path)"""
    os.makedirs(output_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    mp4_path = os.path.join(output_dir, f"record_3d_{ts}.mp4")
    writer = cv2.VideoWriter(mp4_path, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height))
    if writer.isOpened():
        return writer, mp4_path

    avi_path = os.path.join(output_dir, f"record_3d_{ts}.avi")
    writer = cv2.VideoWriter(avi_path, cv2.VideoWriter_fourcc(*"MJPG"), float(fps), (width, height))
    if writer.isOpened():
        return writer, avi_path
    return None, None


def stop_video_recorder(writer):
    """安全釋放 VideoWriter"""
    if writer is not None:
        try:
            writer.release()
        except Exception:
            pass
