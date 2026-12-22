import argparse
import functools
import http.server
import json
import multiprocessing as mp
import os
import socketserver
import subprocess
import threading
import time
from playwright.sync_api import sync_playwright

BASE_DIR = "/home/antigravity/panama_canal_video"


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def start_server():
    handler = functools.partial(QuietHandler, directory=BASE_DIR)
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, port


def render_worker(worker_id: int, port: int, start_frame: int, end_frame: int, fps: int, out_mp4: str):
    url = f"http://127.0.0.1:{port}/scene3d.html"
    total_chunk = end_frame - start_frame
    ff_cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-framerate",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "fast",
        "-crf",
        "17",
        "-r",
        str(fps),
        out_mp4,
    ]

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            args=[
                "--headless=new",
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--use-gl=angle",
                "--use-angle=swiftshader",
                "--enable-webgl",
                "--ignore-gpu-blocklist",
            ],
        )
        page = browser.new_page(viewport={"width": 1080, "height": 1920})
        page.goto(url, wait_until="networkidle")
        page.wait_for_function("() => window.__SCENE_READY__ === true", timeout=20000)

        proc = subprocess.Popen(
            ff_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        t0 = time.time()
        for i, fi in enumerate(range(start_frame, end_frame)):
            ts = fi / float(fps)
            page.evaluate(f"window.setVideoTime({ts:.5f})")
            jpg_bytes = page.screenshot(type="jpeg", quality=95)
            proc.stdin.write(jpg_bytes)
            if (i + 1) % 60 == 0 or (i + 1) == total_chunk:
                elapsed = time.time() - t0
                fps_rate = (i + 1) / max(0.01, elapsed)
                print(
                    f"[Worker {worker_id}] {i+1}/{total_chunk} frames "
                    f"({(i+1)/total_chunk*100:.1f}%) @ {fps_rate:.2f} fps",
                    flush=True,
                )

        proc.stdin.close()
        ret = proc.wait()
        err = proc.stderr.read()
        if ret != 0:
            raise RuntimeError(f"Worker {worker_id} ffmpeg failed: {err.decode()}")

        browser.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=-1)
    parser.add_argument("--out", type=str, default=os.path.join(BASE_DIR, "video_raw.mp4"))
    args = parser.parse_args()

    with open(os.path.join(BASE_DIR, "timeline.json"), "r", encoding="utf-8") as f:
        tl = json.load(f)

    httpd, port = start_server()

    if args.preview:
        url = f"http://127.0.0.1:{port}/scene3d.html"
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path="/usr/bin/google-chrome",
                args=[
                    "--headless=new",
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--enable-webgl",
                    "--ignore-gpu-blocklist",
                ],
            )
            page = browser.new_page(viewport={"width": 1080, "height": 1920})
            page.goto(url, wait_until="networkidle")
            page.wait_for_function("() => window.__SCENE_READY__ === true", timeout=20000)
            kf_dir = os.path.join(BASE_DIR, "keyframes")
            os.makedirs(kf_dir, exist_ok=True)
            samples = [
                ("01_hook", 1.8),
                ("02_problem_slope", 6.8),
                ("03_lock_ladder", 10.5),
                ("04_gate_close", 16.2),
                ("05_valves_open", 18.8),
                ("06_gravity_flow_lift", 24.8),
                ("07_level_equalized", 30.8),
                ("08_front_gate_open", 34.4),
                ("09_three_steps_85ft", 39.2),
                ("10_wide_panama_canal", 45.0),
                ("11_cta_outro", 53.6),
            ]
            for name, ts in samples:
                page.evaluate(f"window.setVideoTime({ts})")
                out_path = os.path.join(kf_dir, f"{name}.png")
                page.screenshot(path=out_path, type="png")
                print(f"Saved {out_path} (t={ts}s)")
            browser.close()

    if args.render:
        fps = tl["fps"]
        total_frames = tl["total_frames"]
        s_frame = max(0, args.start_frame)
        e_frame = total_frames if args.end_frame < 0 else min(total_frames, args.end_frame)
        span = e_frame - s_frame
        n_workers = min(args.workers, span)
        chunks_dir = os.path.join(BASE_DIR, "chunks")
        os.makedirs(chunks_dir, exist_ok=True)

        chunk_size = (span + n_workers - 1) // n_workers
        procs = []
        chunk_paths = []
        t0 = time.time()

        tag = f"{s_frame}_{e_frame}"
        for wid in range(n_workers):
            sf = s_frame + wid * chunk_size
            ef = min(e_frame, s_frame + (wid + 1) * chunk_size)
            if sf >= ef:
                continue
            out_chunk = os.path.join(chunks_dir, f"sub_{tag}_w{wid}.mp4")
            chunk_paths.append(out_chunk)
            proc = mp.Process(
                target=render_worker,
                args=(wid, port, sf, ef, fps, out_chunk),
            )
            proc.start()
            procs.append(proc)

        for proc in procs:
            proc.join()
            if proc.exitcode != 0:
                raise RuntimeError(f"Worker exited with code {proc.exitcode}")

        concat_txt = os.path.join(chunks_dir, f"concat_{tag}.txt")
        with open(concat_txt, "w", encoding="utf-8") as f:
            for cp in chunk_paths:
                f.write(f"file '{cp}'\n")

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                concat_txt,
                "-c",
                "copy",
                args.out,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print(f"RANGE [{s_frame}, {e_frame}) RENDERED in {time.time()-t0:.1f}s -> {args.out}")

    httpd.shutdown()


if __name__ == "__main__":
    main()
