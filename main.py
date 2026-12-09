"""Desktop running-form prototype. Use --help for camera/video and batch options."""
from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import sys
import time
import uuid

import cv2
import numpy as np

from camera import CameraSource, CaptureError, VideoSource, list_cameras
from session_logger import SessionLogger, safe_id
from form_analyzer import FormAnalyzer, FormMeasurement
from pose_estimator import DEFAULT_MODEL, PoseEstimator, download_model
from form_visualizer import FormVisualizer


def arguments(argv=None):
    parser = argparse.ArgumentParser(description="Running Form Analyzer - MediaPipe Tasks FRONT / SIDE")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0)")
    source.add_argument("--video", help="MP4/video file instead of camera")
    parser.add_argument("--backend", choices=["auto", "dshow", "msmf", "any"], default="auto")
    parser.add_argument("--list-cameras", action="store_true")
    parser.add_argument("--max-camera-index", type=int, default=5)
    parser.add_argument("--width", type=int, default=1280, help="Requested camera width")
    parser.add_argument("--height", type=int, default=720, help="Requested camera height")
    parser.add_argument("--processing-width", type=int, default=640, help="Maximum inference input width (aspect preserved)")
    parser.add_argument("--confidence", type=float, default=.5)
    parser.add_argument("--smoothing-window", type=int, default=5, help="Trailing median frame count")
    parser.add_argument("--min-hip-distance-px", type=float, default=10)
    parser.add_argument("--min-hip-distance-ratio", type=float, default=.015)
    parser.add_argument("--mirror", action="store_true", help="Mirror display only; CSV stays in original coordinates")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--download-model", action="store_true", help="Download official lite model and exit")
    parser.add_argument("--view-mode", choices=["front", "side"], default="front")
    parser.add_argument("--participant-id", default="anonymous")
    parser.add_argument("--session-name", default="running_trial")
    parser.add_argument("--trial-group-id", default="trial_" + uuid.uuid4().hex[:12])
    parser.add_argument("--treadmill-speed-kmh", type=float)
    parser.add_argument("--camera-side", choices=["left", "right"], help="Anatomical side nearest the camera (SIDE required)")
    parser.add_argument("--facing", choices=["left", "right"], default="right", help="Runner facing in ORIGINAL unmirrored image")
    parser.add_argument("--notes", default="")
    parser.add_argument("--no-smoothing", action="store_true")
    parser.add_argument("--excursion-window-s", type=float, default=2)
    parser.add_argument("--jump-speed", type=float, default=4, help="Jump gate in normalized image units/s, floor 0.15")
    parser.add_argument("--camera-roll-deg", type=float, help="Measured clockwise image roll; 0 means checked level")
    parser.add_argument("--save-video", action="store_true", help="Explicit opt-in: save original analyzed frames as source.avi")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "output" / "participants")
    parser.add_argument("--record", action="store_true", help="Start recording immediately")
    parser.add_argument("--headless", action="store_true", help="Batch video analysis without a GUI (no playback pacing)")
    parser.add_argument("--max-frames", type=int, default=0, help="Exit after N analyzed frames; 0 = unlimited")
    parser.add_argument("--snapshot", type=Path, help="Save final rendered UI as an image (also works headlessly)")
    args = parser.parse_args(argv)
    if not 0 < args.confidence <= 1:
        parser.error("--confidence must be in (0, 1]")
    for name in ("width", "height", "processing_width", "smoothing_window"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be >= 1")
    if args.camera < 0 or args.max_frames < 0 or args.max_camera_index < 0:
        parser.error("Camera indices and --max-frames must be nonnegative")
    if not 0 <= args.min_hip_distance_ratio <= 1 or not 0 <= args.min_hip_distance_px < float("inf"):
        parser.error("Invalid hip-distance threshold")
    if args.headless and not args.video and not (args.download_model or args.list_cameras):
        parser.error("--headless requires --video")
    try:
        safe_id(args.participant_id)
        safe_id(args.trial_group_id)
    except ValueError as error:
        parser.error(str(error))
    if args.view_mode == "side" and args.camera_side is None and not (args.download_model or args.list_cameras):
        parser.error("SIDE requires --camera-side left or right (anatomical camera side)")
    if args.treadmill_speed_kmh is not None and not 0 <= args.treadmill_speed_kmh < float('inf'):
        parser.error("Invalid treadmill speed")
    if not 0 < args.excursion_window_s < float('inf') or not 0 < args.jump_speed < float('inf'):
        parser.error("Excursion window and jump speed must be positive and finite")
    if args.camera_roll_deg is not None and not -45 <= args.camera_roll_deg <= 45:
        parser.error("Camera roll must be in [-45, 45] degrees")
    return args


def run(args) -> int:
    if args.download_model:
        download_model(args.model)
        return 0
    if args.list_cameras:
        list_cameras(args.max_camera_index, args.backend)
        return 0

    logger = SessionLogger(args.output_dir, args.confidence)
    analyzer = FormAnalyzer(args.view_mode, 1 if args.no_smoothing else args.smoothing_window,
                            args.confidence, args.min_hip_distance_px, args.min_hip_distance_ratio,
                            args.facing, args.excursion_window_s, args.jump_speed, args.camera_roll_deg)
    visualizer = FormVisualizer(args.confidence, args.view_mode, args.facing, args.camera_roll_deg)
    source = estimator = None
    canvas = None
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config["timestamp_domain"] = "video_presentation_ms" if args.video else "host_monotonic_acquisition_ms"
    config["mirror_scope"] = "display only; inference and CSV unmirrored"
    try:
        estimator = PoseEstimator(args.model, args.confidence, args.processing_width)
        source = VideoSource(args.video) if args.video else CameraSource(args.camera, args.backend, args.width, args.height)
        print(f"Source: {args.video or args.camera}, backend={source.backend}, nominal FPS={source.nominal_fps:.2f}")
        config["actual_backend"] = source.backend
        config["nominal_source_fps"] = source.nominal_fps if np.isfinite(source.nominal_fps) else None
        if not args.headless:
            cv2.namedWindow(visualizer.title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(visualizer.title, visualizer.width, visualizer.height)
        if args.record:
            logger.start(config)
        paused = False
        mirror = args.mirror
        image = np.zeros((720, 1280, 3), np.uint8)
        landmarks = None
        measurement = FormMeasurement(analyzer.mode)
        capture_fps = processing_fps = 0.0
        completed = deque(maxlen=60)
        frame_count = 0
        last_received = time.perf_counter()
        status = "Recording: S to save and stop" if args.record else "S to start measurement"
        previous_video_ms = None
        while True:
            iteration_started = time.perf_counter()
            waiting = False
            playback_interval = 1 / source.nominal_fps if source.is_video else 0
            if not paused:
                packet = source.read()
                if packet is None:
                    if source.is_video:
                        print("Video EOF")
                        break
                    waiting = True
                    if time.perf_counter() - last_received > 5:
                        raise CaptureError("No camera frames for 5 seconds. Check USB cable/device permissions; restart capture.")
                else:
                    last_received = time.perf_counter()
                    image, capture_fps = packet.image, packet.camera_fps
                    if source.is_video and previous_video_ms is not None:
                        playback_interval = max(.001, (packet.timestamp_ms - previous_video_ms)/1000)
                    previous_video_ms = packet.timestamp_ms
                    landmarks = estimator.estimate(image, packet.timestamp_ms)
                    h, w = image.shape[:2]
                    measurement = analyzer.analyze(landmarks, w, h, packet.timestamp_ms)
                    if logger.active or logger.rows == 0:
                        visualizer.add(packet.timestamp_ms, measurement)
                    if logger.active and source.is_video:
                        logger.metadata["video_timestamp_fps_fallback_used"] = source.used_fallback
                    logger.log(packet.timestamp_ms, measurement, w, h, capture_fps, image)
                    completed.append(time.perf_counter())
                    if len(completed) > 1:
                        processing_fps = (len(completed)-1) / max(1e-9, completed[-1]-completed[0])
                    frame_count += 1
            canvas = visualizer.render(
                image, None if waiting else landmarks, FormMeasurement(analyzer.mode) if waiting else measurement,
                logger, capture_fps, processing_fps, paused, mirror,
                bool(estimator.last_error), waiting, "video" if source.is_video else "camera", status,
            )
            if args.max_frames and frame_count >= args.max_frames:
                break
            if args.headless:
                continue
            cv2.imshow(visualizer.title, canvas)
            delay = 20 if paused else (max(1, round((playback_interval-(time.perf_counter()-iteration_started))*1000)) if source.is_video else 1)
            key = cv2.waitKey(min(delay, 1000)) & 0xFF
            if cv2.getWindowProperty(visualizer.title, cv2.WND_PROP_VISIBLE) < 1 or key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("s"), ord("S")):
                if logger.active:
                    logger.stop()
                    status = "CSV saved in output directory"
                else:
                    analyzer.reset()
                    visualizer.reset()
                    logger.start(config | {"mirror": mirror})
                    status = "Recording: S to save and stop"
            elif key in (ord("r"), ord("R")):
                logger.stop()  # preserve, rather than silently discard, the active session
                logger.reset()
                analyzer.reset()
                visualizer.reset()
                measurement = FormMeasurement(analyzer.mode)
                status = "Reset / stopped (previous CSV kept)"
            elif key in (ord("p"), ord("P")):
                paused = not paused
                logger.event("pause", paused)
                if not paused:
                    analyzer.reset_temporal()
                    completed.clear()
                    processing_fps = 0
                    last_received = time.perf_counter()
            elif key in (ord("f"), ord("F")):
                mirror = not mirror
                logger.event("display_mirror", mirror)
            elif key in (ord("g"), ord("G")):
                visualizer.cycle_graph()
            elif key in (ord("t"), ord("T")):
                if logger.active and analyzer.mode == "front":
                    logger.mark_step()
                    status = "Manual step boundary (not automatic gait detection)"
                else:
                    status = "Manual step markers require FRONT recording"
            elif key in (ord("m"), ord("M")):
                if logger.active:
                    status = "Stop recording before changing view mode"
                elif analyzer.mode == "front" and args.camera_side is None:
                    status = "For SIDE restart with --camera-side left/right; set --facing"
                else:
                    mode = "side" if analyzer.mode == "front" else "front"
                    analyzer.set_mode(mode)
                    visualizer.set_mode(mode)
                    logger.reset()
                    config["view_mode"] = mode
                    measurement = FormMeasurement(mode)
                    status = f"{mode.upper()} selected. Reposition camera, then S to record"
    finally:
        # Nested cleanup ensures an I/O failure cannot prevent device release.
        try:
            if logger.active and source is not None:
                logger.metadata["video_timestamp_fps_fallback_used"] = getattr(source, "used_fallback", False)
            logger.stop()
        finally:
            try:
                if source:
                    source.close()
            finally:
                try:
                    if estimator:
                        estimator.close()
                finally:
                    if not args.headless:
                        cv2.destroyAllWindows()
        if args.snapshot and canvas is not None:
            args.snapshot.parent.mkdir(parents=True, exist_ok=True)
            # imencode + tofile supports non-ASCII Windows paths.
            ok, encoded = cv2.imencode(args.snapshot.suffix or ".png", canvas)
            if not ok:
                raise OSError(f"Could not encode snapshot: {args.snapshot}")
            encoded.tofile(str(args.snapshot))
            print(f"Snapshot: {args.snapshot}")
    return 0


def main(argv=None):
    args = arguments(argv)
    try:
        return run(args)
    except KeyboardInterrupt:
        print("Interrupted; active CSV closed.")
        return 130
    except (CaptureError, OSError, ValueError, RuntimeError, cv2.error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
