from bike_order.config.state import State
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs
import cv2
import json
import numpy as np
import os
import socket
import threading
import time


os.makedirs("logs", exist_ok=True)

LOG_FILE = (
    "logs/debug_" +
    time.strftime("%Y%m%d_%H%M%S") +
    ".log"
)

debug_logs = deque(maxlen=200)

debug_logs_lock = threading.Lock()

debug_log_sequence = 0

debug_log_rate_limit = {}

debug_log_rate_limit_lock = threading.Lock()


def debug_print(message):

    global debug_log_sequence

    current_time = time.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    log_message = f"[{current_time}] {message}"

    # 1. 终端输出
    print(log_message)


    # 2. 保存网页调试日志
    with debug_logs_lock:
        debug_log_sequence += 1
        debug_logs.append(
            {
                "id": debug_log_sequence,
                "time": current_time,
                "message": str(message)
            }
        )


    # 3. 保存本地文件
    with open(LOG_FILE,"a",encoding="utf-8") as f:
        f.write(log_message+"\n")

def debug_print_rate_limited(key, message, interval=1.0):
    """限制高频调试信息，避免终端和日志I/O挤占远程调试链路。"""
    now = time.monotonic()
    with debug_log_rate_limit_lock:
        last_time = debug_log_rate_limit.get(key)
        if last_time is not None and now - last_time < interval:
            return False
        debug_log_rate_limit[key] = now
    debug_print(message)
    return True


def update_debug_stream(self):
    """编码并更新远程调试流的最新一帧。"""
    stream_server = self.debug_stream_server
    if stream_server is None:
        return False

    now = time.monotonic()
    if now - self.debug_stream_last_update < self.debug_stream_interval:
        return True

    with self.debug_stream_lock:
        if self.debug_stream_server is not stream_server:
            return False
        active_views = tuple(
            index
            for index, viewer_count in enumerate(self.debug_stream_viewers)
            if viewer_count > 0
        )
        encoded_frames = list(self.debug_stream_frames)
    if not active_views:
        # 没有浏览器观看时不做JPEG编码，避免无意义占用控制主循环CPU。
        return True

    debug_views = self.build_debug_views()
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), 60]
    for view in active_views:
        encode_ok, encoded_frame = cv2.imencode(
            ".jpg",
            debug_views[view],
            encode_params,
        )
        if not encode_ok:
            return False
        encoded_frames[view] = encoded_frame.tobytes()

    with self.debug_stream_lock:
        # 停止或重启期间完成的旧编码不能重新写回新一代服务。
        if self.debug_stream_server is not stream_server:
            return False
        self.debug_stream_frames = tuple(encoded_frames)
        self.debug_stream_frame_id += 1
        self.debug_stream_last_update = now
    return True

def start_debug_stream(self, port=8000, host="127.0.0.1"):
    """启动MJPEG服务；默认仅本机，也可显式绑定热点网卡地址。"""
    with self.debug_stream_lifecycle_lock:
        return self._start_debug_stream(port, host)

def _start_debug_stream(self, port, host):
    """在生命周期锁内创建并启动调试服务。"""
    if self.debug_stream_server is not None:
        return False

    bind_host = str(host).strip() or "127.0.0.1"
    bike = self
    debug_page_path = Path(__file__).resolve().with_name("debug_overlay.html")
    try:
        debug_page = debug_page_path.read_bytes()
    except OSError as error:
        debug_print(f"无法读取调试页面 {debug_page_path}: {error}")
        return False

    class DebugStreamHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 5.0

        def handle(self):
            try:
                super().handle()
            except (ConnectionAbortedError, ConnectionResetError, OSError):
                # 浏览器刷新、切换视图或 SSH 隧道重连时属于正常断开。
                pass

        def parse_request(self):
            # 部分 SSH 转发/代理会在请求行前混入 NUL 和制表符。
            cleaned_line = self.raw_requestline.lstrip(b"\x00\t ")
            prefix_length = len(self.raw_requestline) - len(cleaned_line)
            if (
                0 < prefix_length <= 64
                and cleaned_line.startswith((b"GET ", b"POST ", b"HEAD "))
            ):
                self.raw_requestline = cleaned_line
            return super().parse_request()

        def do_GET(self):
            request_path, _, query_string = self.path.partition("?")
            if request_path == "/favicon.ico":
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            if request_path in ("/", "/debug_overlay.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(debug_page)))
                self.send_header("Cache-Control", "no-store")
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'self'; img-src 'self' data:; "
                    "style-src 'unsafe-inline'; script-src 'unsafe-inline'",
                )
                self.end_headers()
                self.wfile.write(debug_page)
                return

            if request_path == "/pixel":
                try:
                    params = parse_qs(query_string)

                    view = int(params["view"][0])
                    x = int(params["x"][0])
                    y = int(params["y"][0])

                    pixel_info = bike.get_debug_pixel(view, x, y)

                    if pixel_info is None:
                        self.send_error(404, "pixel unavailable")
                        return

                    body = json.dumps(pixel_info).encode("utf-8")

                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()

                    self.wfile.write(body)

                except (KeyError, ValueError, IndexError):
                    self.send_error(400, "invalid pixel query")

                return

            if request_path == "/logs":
                try:
                    params = parse_qs(query_string)
                    after = int(params.get("after", ["0"])[0])
                except (TypeError, ValueError):
                    self.send_error(400, "invalid log cursor")
                    return

                with debug_logs_lock:
                    logs = [item for item in debug_logs if item["id"] > after]
                    latest_id = debug_log_sequence

                body = json.dumps(
                    {"items": logs, "last_id": latest_id},
                    ensure_ascii=False,
                ).encode("utf-8")


                self.send_response(200)

                self.send_header(
                    "Content-Type",
                    "application/json;charset=utf-8"
                )

                self.send_header(
                    "Content-Length",
                    str(len(body))
                )

                self.send_header(
                    "Cache-Control",
                    "no-store"
                )

                self.end_headers()

                self.wfile.write(body)

                return

            if request_path == "/telemetry":
                state_name = (
                    bike.state.name
                    if isinstance(bike.state, State)
                    else str(bike.state)
                )
                with bike.debug_stream_lock:
                    stream_frame_id = bike.debug_stream_frame_id
                    stream_last_update = bike.debug_stream_last_update
                stream_frame_age_ms = (
                    max(0, int((time.monotonic() - stream_last_update) * 1000))
                    if stream_last_update > 0
                    else None
                )

                def finite_number(value):
                    if value is None or not np.isfinite(value):
                        return None
                    return float(value)

                body = json.dumps(
                    {
                        "x_error1": bike.x_error1,
                        "x_error": finite_number(bike.x_error),
                        "x_mean1": finite_number(bike.x_mean1),
                        "control_target_valid": bike.control_target_valid,
                        "left_fit_valid": bike.left_fit_valid,
                        "right_fit_valid": bike.right_fit_valid,
                        "lane_pair_valid": bike.lane_pair_valid,
                        "lane_width_px": finite_number(bike.lane_width_px),
                        "left_fit_residual": finite_number(
                            bike.left_fit_residual
                        ),
                        "right_fit_residual": finite_number(
                            bike.right_fit_residual
                        ),
                        "left_fit_y_range": bike.left_fit_y_range,
                        "right_fit_y_range": bike.right_fit_y_range,
                        "task": bike.task,
                        "state": state_name,
                        "perspective_api": 1,
                        "stream_frame_id": stream_frame_id,
                        "stream_frame_age_ms": stream_frame_age_ms,
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            if request_path != "/stream.mjpg":
                self.send_error(404)
                return

            try:
                params = parse_qs(query_string)
                view = int(params.get("view", ["0"])[0])
                if view not in (0, 1, 2):
                    raise ValueError
            except (TypeError, ValueError):
                self.send_error(400, "invalid stream view")
                return

            registered_viewer = False
            with bike.debug_stream_lock:
                # stop/restart 后到达的旧请求不能污染新服务的观看计数。
                if bike.debug_stream_server is not self.server:
                    self.close_connection = True
                    return
                bike.debug_stream_viewers[view] += 1
                registered_viewer = True
            try:
                # 弱热点半开连接必须有有限写等待；缓存帧心跳会触发失效检测。
                self.connection.settimeout(5.0)
                self.connection.setsockopt(
                    socket.SOL_SOCKET,
                    socket.SO_KEEPALIVE,
                    1,
                )
                self.close_connection = True
                self.send_response(200)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Pragma", "no-cache")
                self.send_header("Connection", "close")
                self.send_header(
                    "Content-Type",
                    "multipart/x-mixed-replace; boundary=frame",
                )
                self.end_headers()
                last_frame_id = -1
                last_send_time = 0.0
                while bike.debug_stream_server is self.server:
                    with bike.debug_stream_lock:
                        frame_id = bike.debug_stream_frame_id
                        frame = bike.debug_stream_frames[view]
                    now = time.monotonic()
                    if frame is None:
                        time.sleep(0.05)
                        continue
                    if (
                        frame_id == last_frame_id
                        and now - last_send_time < 2.0
                    ):
                        time.sleep(0.05)
                        continue
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    content_length = (
                        f"Content-Length: {len(frame)}\r\n\r\n"
                    ).encode("ascii")
                    self.wfile.write(content_length)
                    self.wfile.write(frame)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                    last_frame_id = frame_id
                    last_send_time = time.monotonic()
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
                pass
            finally:
                with bike.debug_stream_lock:
                    if (
                        registered_viewer
                        and bike.debug_stream_server is self.server
                    ):
                        bike.debug_stream_viewers[view] = max(
                            0,
                            bike.debug_stream_viewers[view] - 1,
                        )

        def do_POST(self):
            request_path, _, _ = self.path.partition("?")
            if request_path not in ("/set_perspective", "/set_perspective/"):
                body = json.dumps(
                    {"error": "unknown debug POST endpoint"},
                    ensure_ascii=False,
                ).encode("utf-8")
                self.send_response(404)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                if content_length <= 0 or content_length > 4096:
                    raise ValueError("请求内容长度无效")
                payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
                result = bike.set_perspective(payload.get("points"))
                body = json.dumps(result, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
            except (AttributeError, TypeError, ValueError, json.JSONDecodeError) as error:
                body = json.dumps(
                    {"error": str(error)},
                    ensure_ascii=False,
                ).encode("utf-8")
                self.send_response(400)
            except Exception as error:
                debug_print(f"保存透视矩阵失败: {error}")
                body = json.dumps(
                    {"error": "保存透视矩阵失败"},
                    ensure_ascii=False,
                ).encode("utf-8")
                self.send_response(500)

            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            return

    try:
        self.debug_stream_server = ThreadingHTTPServer(
            (bind_host, port),
            DebugStreamHandler,
        )
        self.debug_stream_server.daemon_threads = True
        self.debug_stream_thread = threading.Thread(
            target=self.debug_stream_server.serve_forever,
            name="bike-debug-stream",
            daemon=True,
        )
        self.debug_stream_thread.start()
        actual_port = self.debug_stream_server.server_address[1]
        debug_print(
            f"远程视觉调试已启动: http://{bind_host}:{actual_port}"
        )
        return True
    except Exception as e:
        self.debug_stream_server = None
        self.debug_stream_thread = None
        debug_print(f"start_debug_stream异常: {e}")
        return False

def stop_debug_stream(self):
    """停止远程调试服务并清空缓存帧。"""
    with self.debug_stream_lifecycle_lock:
        return self._stop_debug_stream()

def _stop_debug_stream(self):
    """在生命周期锁内停止调试服务。"""
    if self.debug_stream_server is None:
        return False
    server = self.debug_stream_server
    thread = self.debug_stream_thread
    self.debug_stream_server = None
    self.debug_stream_thread = None
    server.shutdown()
    server.server_close()
    if thread is not None:
        thread.join(timeout=1)
    with self.debug_stream_lock:
        self.debug_stream_frames = (None, None, None)
        self.debug_stream_viewers = [0, 0, 0]
    debug_print("远程视觉调试已关闭")
    return True
