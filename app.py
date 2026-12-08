import argparse
import atexit
import os
import socket
import threading
import time
import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, Response, send_from_directory
# pyrefly: ignore [missing-import]
import pyorbbecsdk as ob

from measure_core import (
    depth_to_colormap,
    draw_label_box,
    fit_circle_from_roi,
    get_point_z,
    get_surface_z,
    pixel_to_3d,
    set_laser_enabled,
    start_video_recorder,
    stop_video_recorder,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
CAPTURES_DIR = os.path.join(OUTPUT_DIR, "captures")
RECORDINGS_DIR = os.path.join(OUTPUT_DIR, "recordings")
os.makedirs(CAPTURES_DIR, exist_ok=True)
os.makedirs(RECORDINGS_DIR, exist_ok=True)

app = Flask(__name__, template_folder="templates", static_folder="static")


def get_lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


class MeasureAppState:
    def __init__(self, width=1280, height=800, fps=15, laser=False, rgb_only=False, demo=False, plane_z=None, scale=1.0):
        self.lock = threading.Lock()
        self.req_width = width
        self.req_height = height
        self.req_fps = fps
        self.laser_enabled = laser
        self.rgb_only = rgb_only
        self.demo_mode = demo

        self.measure_mode = "2pt"  # "2pt" or "circle"
        self.view_mode = "rgb"     # "rgb", "depth", "overlay"
        self.plane_z_mm = plane_z
        self.scale_factor = scale

        self.pt1 = None
        self.pt2 = None
        self.hover_pos = None
        self.circle_target = None

        self.connected = False
        self.device_name = "Demo Virtual Camera" if demo else "Connecting..."
        self.serial = "DEMO-000" if demo else "-"
        self.actual_width = width
        self.actual_height = height
        self.live_fps = 0.0
        self.status_message = "Initializing..."
        self.last_error = None

        self.fx = 613.1 if width >= 1280 else 306.55
        self.fy = 613.4 if width >= 1280 else 306.704
        self.cx = width / 2.0
        self.cy = height / 2.0
        self.camera_matrix = np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        self.dist_coeffs = None

        self.latest_bgr = None
        self.latest_depth = None
        self.latest_depth_scale = 1.0
        self.latest_display = None
        self.latest_jpeg = None

        self.last_raw_dist_mm = None
        self.last_len_mm = None
        self.last_dz_mm = None
        self.last_px_dist = None
        self.last_circle_info = None
        self.hover_z_mm = None

        self.is_recording = False
        self.video_writer = None
        self.record_path = None
        self.record_start_time = 0.0

        self.active_dev = None
        self.stop_event = threading.Event()
        self.pending_laser_sync = False


state: MeasureAppState = None


def build_waiting_frame(w, h, title, subtitle=""):
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:] = (18, 20, 26)
    cv2.putText(frame, title, (40, h // 2 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.85 if w >= 900 else 0.58, (0, 220, 255), 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(frame, subtitle, (40, h // 2 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55 if w >= 900 else 0.42, (180, 190, 205), 1, cv2.LINE_AA)
    return frame


def render_annotated_frame(st: MeasureAppState, bgr_img, depth_img, depth_scale):
    """根據目前點位、圓形鎖定與視圖模式繪製輸出影像，並更新量測結果"""
    h, w = bgr_img.shape[:2]

    if st.view_mode == "depth" and depth_img is not None:
        base = depth_to_colormap(depth_img, scale_unit=depth_scale)
    elif st.view_mode == "overlay" and depth_img is not None:
        d_col = depth_to_colormap(depth_img, scale_unit=depth_scale)
        base = cv2.addWeighted(bgr_img, 0.58, d_col, 0.42, 0)
    else:
        base = bgr_img.copy()

    font_scale = 0.52 if w <= 720 else 0.70

    # 1. 已鎖定的圓形物體
    if st.circle_target is not None:
        tcx, tcy = st.circle_target["circle_center"]
        cr = int(st.circle_target["circle_radius"])
        dia_px = st.circle_target["dia_px"]

        cv2.circle(base, (tcx, tcy), cr, (0, 255, 255), 3)
        cv2.circle(base, (tcx, tcy), 5, (0, 0, 255), -1)

        circle_roi = max(6, int(15 * w / 1280))
        z_mm = (
            st.plane_z_mm
            if st.plane_z_mm is not None
            else get_surface_z(depth_img, tcx, tcy, radius_roi=circle_roi, scale_unit=depth_scale)
        )
        if z_mm is not None and z_mm > 50 and st.fx > 0:
            real_dia_mm = ((dia_px * z_mm) / st.fx) * st.scale_factor
            txt_info = f"Dia: {dia_px:.0f}px | Z: {z_mm:.1f}mm | Real: {real_dia_mm:.2f} mm"
            st.last_circle_info = {
                "dia_px": round(dia_px, 1),
                "z_mm": round(z_mm, 1),
                "real_mm": round(real_dia_mm, 2),
                "center": [tcx, tcy],
            }
        else:
            txt_info = f"Dia: {dia_px:.0f}px (Depth Searching...)"
            st.last_circle_info = {"dia_px": round(dia_px, 1), "z_mm": None, "real_mm": None, "center": [tcx, tcy]}

        draw_label_box(base, txt_info, tcx, tcy - cr, color=(0, 255, 255), font_scale=font_scale)
    else:
        st.last_circle_info = None

    # 2. 任意兩點 3D 量測
    if st.pt1 is not None:
        p1 = tuple(st.pt1)
        cv2.circle(base, p1, 5, (0, 255, 0), -1)
        cv2.circle(base, p1, 10, (0, 255, 0), 1)
        z1 = st.plane_z_mm if st.plane_z_mm is not None else get_point_z(depth_img, p1[0], p1[1], scale_unit=depth_scale)
        p1_label = f"P1 ({z1:.0f}mm)" if z1 is not None else "P1 (No Z)"
        cv2.putText(base, p1_label, (min(w - 115, p1[0] + 10), max(30, p1[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 1, cv2.LINE_AA)

        if st.pt2 is not None:
            p2 = tuple(st.pt2)
            cv2.line(base, p1, p2, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(base, p2, 5, (0, 255, 255), -1)
            cv2.circle(base, p2, 10, (0, 255, 255), 1)

            z2 = st.plane_z_mm if st.plane_z_mm is not None else get_point_z(depth_img, p2[0], p2[1], scale_unit=depth_scale)
            p2_label = f"P2 ({z2:.0f}mm)" if z2 is not None else "P2 (No Z)"
            cv2.putText(base, p2_label, (min(w - 115, p2[0] + 10), min(h - 10, p2[1] + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)

            px_dist = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
            st.last_px_dist = round(px_dist, 1)

            if z1 is not None and z2 is not None and st.fx > 0 and st.fy > 0:
                p1_3d = pixel_to_3d(p1[0], p1[1], z1, st.camera_matrix, st.dist_coeffs)
                p2_3d = pixel_to_3d(p2[0], p2[1], z2, st.camera_matrix, st.dist_coeffs)
                raw_dist = float(np.linalg.norm(p2_3d - p1_3d))
                st.last_raw_dist_mm = raw_dist
                st.last_len_mm = round(raw_dist * st.scale_factor, 2)
                st.last_dz_mm = round(float(abs(p2_3d[2] - p1_3d[2])), 1)
                if st.plane_z_mm is not None:
                    txt_info = f"Len: {st.last_len_mm:.2f} mm [Plane Z:{st.plane_z_mm:.0f}mm] ({px_dist:.0f}px)"
                else:
                    txt_info = f"Len: {st.last_len_mm:.2f} mm | dZ:{st.last_dz_mm:.1f}mm ({px_dist:.0f}px)"
            else:
                st.last_raw_dist_mm = None
                st.last_len_mm = None
                st.last_dz_mm = None
                txt_info = f"Dist: {px_dist:.1f} px (Need Depth at P1/P2)"

            draw_label_box(base, txt_info, (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2, color=(0, 255, 255), font_scale=font_scale)
        else:
            st.last_raw_dist_mm = None
            st.last_len_mm = None
            st.last_dz_mm = None
            st.last_px_dist = None
    else:
        st.last_raw_dist_mm = None
        st.last_len_mm = None
        st.last_dz_mm = None
        st.last_px_dist = None

    # 3. 更新游標即時深度
    if st.hover_pos is not None:
        hx, hy = st.hover_pos
        hz = st.plane_z_mm if st.plane_z_mm is not None else get_point_z(depth_img, hx, hy, scale_unit=depth_scale)
        st.hover_z_mm = round(hz, 1) if hz is not None else None
    else:
        st.hover_z_mm = None

    # 4. 錄影處理
    if st.is_recording:
        if st.video_writer is None:
            writer, rec_path = start_video_recorder(RECORDINGS_DIR, w, h, st.req_fps)
            if writer is not None:
                st.video_writer = writer
                st.record_path = rec_path
                st.record_start_time = time.time()
            else:
                st.is_recording = False
                st.last_error = "無法建立錄影檔案"

        if st.is_recording and st.video_writer is not None:
            elapsed = int(time.time() - st.record_start_time)
            rec_text = f"REC {elapsed // 60:02d}:{elapsed % 60:02d}"
            rx1, ry1, rx2, ry2 = w - 126, 12, w - 12, 40
            cv2.rectangle(base, (rx1, ry1), (rx2, ry2), (20, 20, 20), -1)
            cv2.rectangle(base, (rx1, ry1), (rx2, ry2), (0, 0, 255), 1)
            cv2.circle(base, (rx1 + 13, (ry1 + ry2) // 2), 5, (0, 0, 255), -1)
            cv2.putText(base, rec_text, (rx1 + 24, ry2 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
            st.video_writer.write(base)

    return base


def update_encoded_frame(st: MeasureAppState, display_frame):
    ok, buf = cv2.imencode(".jpg", display_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if ok:
        st.latest_display = display_frame
        st.latest_jpeg = buf.tobytes()


def run_demo_loop(st: MeasureAppState):
    """無相機時可使用的離線展示模式 (--demo)"""
    w, h = st.req_width, st.req_height
    t0 = time.time()
    frames_count = 0
    while not st.stop_event.is_set():
        bgr = np.zeros((h, w, 3), dtype=np.uint8)
        bgr[:] = (36, 40, 48)
        cv2.rectangle(bgr, (int(w * 0.12), int(h * 0.14)), (int(w * 0.88), int(h * 0.86)), (55, 60, 68), -1)
        cx, cy = w // 2, h // 2
        radius = int(min(w, h) * 0.18)
        cv2.circle(bgr, (cx, cy), radius, (195, 200, 205), -1)
        cv2.circle(bgr, (cx, cy), int(radius * 0.55), (125, 130, 138), 3)
        cv2.circle(bgr, (cx, cy), int(radius * 0.25), (45, 48, 52), -1)
        cv2.putText(bgr, "DEMO MODE (No Camera)", (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 175, 195), 1, cv2.LINE_AA)

        depth = np.full((h, w), 365, dtype=np.uint16)
        cv2.circle(depth, (cx, cy), radius, 350, -1)

        with st.lock:
            st.connected = True
            st.status_message = "Demo 模式運行中"
            st.latest_bgr = bgr
            st.latest_depth = depth
            st.latest_depth_scale = 1.0
            disp = render_annotated_frame(st, bgr, depth, 1.0)
            update_encoded_frame(st, disp)

        frames_count += 1
        dt = time.time() - t0
        if dt >= 1.0:
            with st.lock:
                st.live_fps = round(frames_count / dt, 1)
            t0 = time.time()
            frames_count = 0
        time.sleep(1.0 / max(1, st.req_fps))


def run_camera_loop(st: MeasureAppState):
    """背景取流執行緒：支援斷線自動重連與無螢幕環境"""
    while not st.stop_event.is_set():
        pipe = None
        try:
            ctx = ob.Context()
            dev_list = ctx.query_devices()
            if dev_list.get_count() == 0:
                with st.lock:
                    st.connected = False
                    st.active_dev = None
                    st.status_message = "未偵測到 Orbbec Gemini 336L，等待連線中..."
                    wait_img = build_waiting_frame(st.req_width, st.req_height, "Waiting for Orbbec Gemini 336L...", "Check USB 3.0 cable / power and wait for auto-reconnect")
                    update_encoded_frame(st, wait_img)
                time.sleep(2.0)
                continue

            dev = dev_list.get_device_by_index(0)
            dev_info = dev.get_device_info()
            with st.lock:
                st.device_name = dev_info.get_name()
                st.serial = dev_info.get_serial_number()
                st.active_dev = dev
                ok_l, msg_l = set_laser_enabled(dev, st.laser_enabled)
                st.status_message = msg_l

            pipe = ob.Pipeline(dev)
            config = ob.Config()

            c_list = pipe.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
            c_prof = c_list.get_video_stream_profile(st.req_width, st.req_height, ob.OBFormat.RGB, st.req_fps)
            config.enable_stream(c_prof)

            if not st.rgb_only:
                d_list = pipe.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR)
                d_prof = d_list.get_video_stream_profile(st.req_width, st.req_height, ob.OBFormat.Y16, st.req_fps)
                config.enable_stream(d_prof)
                try:
                    config.set_align_mode(ob.OBAlignMode.SW_MODE)
                except Exception:
                    pass

            pipe.start(config)
            param = pipe.get_camera_param()
            fx = param.rgb_intrinsic.fx
            fy = param.rgb_intrinsic.fy
            cx = param.rgb_intrinsic.cx
            cy = param.rgb_intrinsic.cy
            dist = param.rgb_distortion

            with st.lock:
                st.fx = fx
                st.fy = fy
                st.cx = cx
                st.cy = cy
                st.camera_matrix = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
                st.dist_coeffs = np.array([dist.k1, dist.k2, dist.p1, dist.p2, dist.k3, dist.k4, dist.k5, dist.k6], dtype=np.float64)
                st.connected = True
                st.last_error = None
                st.status_message = f"串流中 ({st.req_width}x{st.req_height} @ {st.req_fps}fps)"

            t0 = time.time()
            frames_count = 0
            timeout_streak = 0

            while not st.stop_event.is_set():
                with st.lock:
                    need_laser_sync = st.pending_laser_sync
                    target_laser = st.laser_enabled
                    st.pending_laser_sync = False

                if need_laser_sync:
                    ok_l, msg_l = set_laser_enabled(dev, target_laser)
                    with st.lock:
                        st.status_message = msg_l

                frames = pipe.wait_for_frames(150)
                color_frame = frames.get_color_frame() if frames is not None else None
                depth_frame = frames.get_depth_frame() if frames is not None else None

                if color_frame is None:
                    timeout_streak += 1
                    if timeout_streak >= 20:
                        raise RuntimeError("相機影格逾時（可能發生 USB 斷線或供電壓降）")
                    continue

                timeout_streak = 0
                c_w = color_frame.get_width()
                c_h = color_frame.get_height()
                c_data = np.frombuffer(color_frame.get_data(), dtype=np.uint8)
                bgr_img = cv2.cvtColor(c_data.reshape((c_h, c_w, 3)), cv2.COLOR_RGB2BGR)

                depth_img = None
                depth_scale = 1.0
                if depth_frame is not None:
                    d_w = depth_frame.get_width()
                    d_h = depth_frame.get_height()
                    d_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
                    depth_img = d_data.reshape((d_h, d_w))
                    try:
                        depth_scale = depth_frame.get_depth_scale()
                    except Exception:
                        depth_scale = 1.0

                with st.lock:
                    st.actual_width = c_w
                    st.actual_height = c_h
                    st.latest_bgr = bgr_img
                    st.latest_depth = depth_img
                    st.latest_depth_scale = depth_scale
                    disp = render_annotated_frame(st, bgr_img, depth_img, depth_scale)
                    update_encoded_frame(st, disp)

                frames_count += 1
                dt = time.time() - t0
                if dt >= 1.0:
                    with st.lock:
                        st.live_fps = round(frames_count / dt, 1)
                    t0 = time.time()
                    frames_count = 0

        except Exception as exc:
            with st.lock:
                st.connected = False
                st.active_dev = None
                st.live_fps = 0.0
                st.last_error = str(exc)
                st.status_message = "相機連線中斷，2 秒後自動重連..."
                if st.is_recording and st.video_writer is not None:
                    stop_video_recorder(st.video_writer)
                    st.video_writer = None
                    st.is_recording = False
                err_img = build_waiting_frame(st.req_width, st.req_height, "Camera Disconnected - Reconnecting...", str(exc)[:80])
                update_encoded_frame(st, err_img)
            time.sleep(2.0)
        finally:
            if pipe is not None:
                try:
                    pipe.stop()
                except Exception:
                    pass


def mjpeg_generator():
    while not state.stop_event.is_set():
        with state.lock:
            jpg = state.latest_jpeg
        if jpg is not None:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
        time.sleep(1.0 / max(5, state.req_fps))


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(mjpeg_generator(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/status")
def api_status():
    captures = sorted(
        [f for f in os.listdir(CAPTURES_DIR) if f.lower().endswith((".jpg", ".png"))],
        reverse=True,
    )[:8]
    recordings = sorted(
        [f for f in os.listdir(RECORDINGS_DIR) if f.lower().endswith((".mp4", ".avi"))],
        reverse=True,
    )[:8]

    with state.lock:
        rec_elapsed = int(time.time() - state.record_start_time) if state.is_recording and state.record_start_time > 0 else 0
        return jsonify({
            "connected": state.connected,
            "demo_mode": state.demo_mode,
            "device_name": state.device_name,
            "serial": state.serial,
            "width": state.actual_width,
            "height": state.actual_height,
            "fps": state.live_fps,
            "fx": round(state.fx, 2),
            "fy": round(state.fy, 2),
            "measure_mode": state.measure_mode,
            "view_mode": state.view_mode,
            "laser_enabled": state.laser_enabled,
            "plane_z_mm": round(state.plane_z_mm, 1) if state.plane_z_mm is not None else None,
            "scale_factor": round(state.scale_factor, 4),
            "pt1": list(state.pt1) if state.pt1 is not None else None,
            "pt2": list(state.pt2) if state.pt2 is not None else None,
            "last_len_mm": state.last_len_mm,
            "last_dz_mm": state.last_dz_mm,
            "last_px_dist": state.last_px_dist,
            "circle_info": state.last_circle_info,
            "hover_z_mm": state.hover_z_mm,
            "is_recording": state.is_recording,
            "record_elapsed": rec_elapsed,
            "status_message": state.status_message,
            "last_error": state.last_error,
            "captures": captures,
            "recordings": recordings,
        })


@app.route("/api/click", methods=["POST"])
def api_click():
    data = request.get_json(silent=True) or {}
    x = int(round(float(data.get("x", -1))))
    y = int(round(float(data.get("y", -1))))

    with state.lock:
        if state.latest_bgr is None:
            return jsonify({"ok": False, "error": "尚無影像影格"}), 400
        h, w = state.latest_bgr.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            return jsonify({"ok": False, "error": "座標超出影像範圍"}), 400

        if state.measure_mode == "2pt":
            if state.pt1 is None or state.pt2 is not None:
                state.pt1 = (x, y)
                state.pt2 = None
                state.status_message = f"已設定起點 P1 ({x}, {y})"
            else:
                state.pt2 = (x, y)
                state.status_message = f"已設定終點 P2 ({x}, {y})"
        else:
            fit = fit_circle_from_roi(state.latest_bgr, x, y)
            if fit is not None:
                state.circle_target = fit
                state.status_message = f"已鎖定圓形: 直徑 {fit['dia_px']:.1f}px"
            else:
                state.status_message = "未在點擊處偵測到封閉圓形輪廓"
        return jsonify({"ok": True, "status_message": state.status_message})


@app.route("/api/hover", methods=["POST"])
def api_hover():
    data = request.get_json(silent=True) or {}
    x = data.get("x")
    y = data.get("y")
    with state.lock:
        if x is None or y is None:
            state.hover_pos = None
            state.hover_z_mm = None
            return jsonify({"ok": True, "hover_z_mm": None})
        ix = max(0, min(state.actual_width - 1, int(round(float(x)))))
        iy = max(0, min(state.actual_height - 1, int(round(float(y)))))
        state.hover_pos = (ix, iy)
        hz = (
            state.plane_z_mm
            if state.plane_z_mm is not None
            else get_point_z(state.latest_depth, ix, iy, scale_unit=state.latest_depth_scale)
        )
        state.hover_z_mm = round(hz, 1) if hz is not None else None
        preview = None
        if state.measure_mode == "2pt" and state.pt1 is not None and state.pt2 is None and hz is not None and state.fx > 0 and state.fy > 0:
            z1 = state.plane_z_mm if state.plane_z_mm is not None else get_point_z(state.latest_depth, state.pt1[0], state.pt1[1], scale_unit=state.latest_depth_scale)
            if z1 is not None:
                p1_3d = pixel_to_3d(state.pt1[0], state.pt1[1], z1, state.camera_matrix, state.dist_coeffs)
                p2_3d = pixel_to_3d(ix, iy, hz, state.camera_matrix, state.dist_coeffs)
                preview = round(float(np.linalg.norm(p2_3d - p1_3d)) * state.scale_factor, 2)
        return jsonify({"ok": True, "hover_z_mm": state.hover_z_mm, "preview_len_mm": preview})


@app.route("/api/mode", methods=["POST"])
def api_mode():
    data = request.get_json(silent=True) or {}
    mode = data.get("mode")
    with state.lock:
        if mode in ("2pt", "circle"):
            state.measure_mode = mode
        else:
            state.measure_mode = "circle" if state.measure_mode == "2pt" else "2pt"
        state.status_message = "已切換為：兩點 3D 測距" if state.measure_mode == "2pt" else "已切換為：圓形直徑偵測"
        return jsonify({"ok": True, "measure_mode": state.measure_mode})


@app.route("/api/view_mode", methods=["POST"])
def api_view_mode():
    data = request.get_json(silent=True) or {}
    vm = data.get("view_mode", "rgb")
    if vm not in ("rgb", "depth", "overlay"):
        return jsonify({"ok": False, "error": "Invalid view_mode"}), 400
    with state.lock:
        state.view_mode = vm
        state.status_message = f"畫面顯示切換為: {vm.upper()}"
        return jsonify({"ok": True, "view_mode": state.view_mode})


@app.route("/api/clear", methods=["POST"])
def api_clear():
    with state.lock:
        state.pt1 = None
        state.pt2 = None
        state.circle_target = None
        state.last_raw_dist_mm = None
        state.last_len_mm = None
        state.last_dz_mm = None
        state.last_px_dist = None
        state.last_circle_info = None
        state.status_message = "已清除畫面上所有量測標記"
        return jsonify({"ok": True})


@app.route("/api/plane_z", methods=["POST"])
def api_plane_z():
    data = request.get_json(silent=True) or {}
    action = data.get("action", "toggle")
    with state.lock:
        if action == "clear" or (action == "toggle" and state.plane_z_mm is not None):
            state.plane_z_mm = None
            state.status_message = "已解除平面深度鎖定"
            return jsonify({"ok": True, "plane_z_mm": None})

        if "value" in data and data["value"] is not None:
            val = float(data["value"])
            if val <= 50:
                return jsonify({"ok": False, "error": "Z 深度需大於 50 mm"}), 400
            state.plane_z_mm = val
            state.status_message = f"已手動鎖定平面 Z = {val:.1f} mm"
            return jsonify({"ok": True, "plane_z_mm": state.plane_z_mm})

        sample_pt = None
        if "x" in data and "y" in data:
            sample_pt = (int(round(float(data["x"]))), int(round(float(data["y"]))))
        else:
            sample_pt = state.hover_pos or (state.circle_target["circle_center"] if state.circle_target else state.pt1)

        if sample_pt is None or state.latest_depth is None:
            return jsonify({"ok": False, "error": "請先將游標移至有效深度位置或直接輸入 Z 值"}), 400

        hz = get_point_z(state.latest_depth, sample_pt[0], sample_pt[1], scale_unit=state.latest_depth_scale)
        if hz is None:
            return jsonify({"ok": False, "error": "該座標目前沒有有效深度資料"}), 400
        state.plane_z_mm = hz
        state.status_message = f"已鎖定平面 Z = {hz:.1f} mm"
        return jsonify({"ok": True, "plane_z_mm": round(hz, 1)})


@app.route("/api/laser", methods=["POST"])
def api_laser():
    data = request.get_json(silent=True) or {}
    with state.lock:
        if "enabled" in data:
            state.laser_enabled = bool(data["enabled"])
        else:
            state.laser_enabled = not state.laser_enabled
        if state.demo_mode:
            state.status_message = f"Demo 模式模擬 IR 雷射: {'ON' if state.laser_enabled else 'OFF'}"
        elif state.active_dev is not None:
            state.pending_laser_sync = True
            state.status_message = f"正在{'開啟' if state.laser_enabled else '關閉'} IR 雷射..."
        else:
            return jsonify({"ok": False, "error": "相機尚未連線"}), 400
        return jsonify({"ok": True, "laser_enabled": state.laser_enabled})


@app.route("/api/calibrate", methods=["POST"])
def api_calibrate():
    data = request.get_json(silent=True) or {}
    with state.lock:
        if data.get("reset"):
            state.scale_factor = 1.0
            state.status_message = "已重設尺寸倍率為 1.0000"
            return jsonify({"ok": True, "scale_factor": 1.0})

        real_mm = float(data.get("real_mm", 0))
        if real_mm <= 0:
            return jsonify({"ok": False, "error": "請輸入大於 0 的實際尺寸 (mm)"}), 400
        if state.last_raw_dist_mm is None or state.last_raw_dist_mm <= 0:
            return jsonify({"ok": False, "error": "請先完成一次兩點連線量測 (P1->P2)"}), 400
        state.scale_factor = real_mm / state.last_raw_dist_mm
        state.status_message = f"已校正倍率為 x{state.scale_factor:.4f}"
        return jsonify({"ok": True, "scale_factor": round(state.scale_factor, 4)})


@app.route("/api/snapshot", methods=["POST"])
def api_snapshot():
    with state.lock:
        if state.latest_display is None:
            return jsonify({"ok": False, "error": "尚無影像可截圖"}), 400
        fname = f"capture_3d_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
        fpath = os.path.join(CAPTURES_DIR, fname)
        cv2.imwrite(fpath, state.latest_display)
        state.status_message = f"截圖已儲存: {fname}"
        return jsonify({"ok": True, "filename": fname, "url": f"/outputs/captures/{fname}"})


@app.route("/api/record", methods=["POST"])
def api_record():
    data = request.get_json(silent=True) or {}
    action = data.get("action", "toggle")
    with state.lock:
        want_start = (not state.is_recording) if action == "toggle" else (action == "start")
        if want_start:
            if not state.is_recording:
                state.is_recording = True
                state.status_message = "錄影啟動中..."
            return jsonify({"ok": True, "is_recording": True})
        else:
            saved_name = os.path.basename(state.record_path) if state.record_path else None
            if state.video_writer is not None:
                stop_video_recorder(state.video_writer)
                state.video_writer = None
            state.is_recording = False
            state.record_path = None
            state.status_message = f"錄影已儲存: {saved_name}" if saved_name else "已停止錄影"
            return jsonify({"ok": True, "is_recording": False, "filename": saved_name})


@app.route("/outputs/<path:subpath>")
def serve_output(subpath):
    return send_from_directory(OUTPUT_DIR, subpath, as_attachment=True)


def cleanup():
    if state is None:
        return
    state.stop_event.set()
    with state.lock:
        if state.video_writer is not None:
            stop_video_recorder(state.video_writer)
            state.video_writer = None


def main():
    global state
    parser = argparse.ArgumentParser(description="Orbbec Gemini 336L 網頁版 3D 空間量測系統（支援樹莓派 5 無螢幕模式）")
    parser.add_argument("--host", default="0.0.0.0", help="監聽 IP (預設 0.0.0.0)")
    parser.add_argument("--port", type=int, default=5000, help="HTTP 埠號 (預設 5000)")
    parser.add_argument("--width", type=int, default=1280, help="串流寬度 (預設 1280)")
    parser.add_argument("--height", type=int, default=800, help="串流高度 (預設 800)")
    parser.add_argument("--fps", type=int, default=15, help="串流幀率 (預設 15)")
    parser.add_argument("--laser", action="store_true", help="啟動時開啟 IR 雷射（需足瓦供電）")
    parser.add_argument("--rgb-only", action="store_true", help="僅開 RGB（不啟用 Depth）")
    parser.add_argument("--plane-z", type=float, default=None, help="啟動時鎖定平面深度 Z (mm)")
    parser.add_argument("--scale", type=float, default=1.0, help="尺寸倍率校正係數 (預設 1.0)")
    parser.add_argument("--demo", action="store_true", help="無相機離線展示模式")
    args = parser.parse_args()

    state = MeasureAppState(
        width=args.width,
        height=args.height,
        fps=args.fps,
        laser=args.laser,
        rgb_only=args.rgb_only,
        demo=args.demo,
        plane_z=args.plane_z,
        scale=args.scale,
    )
    atexit.register(cleanup)

    worker = threading.Thread(target=run_demo_loop if args.demo else run_camera_loop, args=(state,), daemon=True)
    worker.start()

    lan_ip = get_lan_ip()
    print("=" * 60)
    print("🌐 Orbbec Gemini 336L 網頁版 3D 量測伺服器已啟動")
    print(f"👉 本機開啟：http://127.0.0.1:{args.port}")
    print(f"👉 區網瀏覽器（Mac / Firefox）：http://{lan_ip}:{args.port}")
    print("=" * 60)

    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
