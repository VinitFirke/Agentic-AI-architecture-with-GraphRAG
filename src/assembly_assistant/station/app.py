"""Station entry point: show the live color image of the RealSense D435.

Run with:  python -m assembly_assistant.station.app
"""

import sys

import cv2
import numpy as np
import pyrealsense2 as rs

from assembly_assistant.station import config


def start_camera() -> tuple[rs.pipeline, rs.pipeline_profile]:
    """Start the D435 color stream. Exit with code 1 if it fails."""
    pipeline = rs.pipeline()
    cfg = rs.config()
    if config.CAMERA_SERIAL:
        cfg.enable_device(config.CAMERA_SERIAL)
    cfg.enable_stream(
        rs.stream.color,
        config.COLOR_WIDTH,
        config.COLOR_HEIGHT,
        rs.format.bgr8,
        config.COLOR_FPS,
    )
    try:
        profile = pipeline.start(cfg)
    except RuntimeError as err:
        print(f"Cannot start the RealSense camera: {err}", file=sys.stderr)
        print(
            "Check: camera plugged into a USB 3 port, udev rules installed, "
            "no other program (e.g. realsense-viewer) using it, and "
            f"{config.COLOR_WIDTH}x{config.COLOR_HEIGHT}@{config.COLOR_FPS} is supported.",
            file=sys.stderr,
        )
        sys.exit(1)
    return pipeline, profile


def print_camera_info(profile: rs.pipeline_profile) -> None:
    device = profile.get_device()
    usb = device.get_info(rs.camera_info.usb_type_descriptor)
    print(f"Camera:   {device.get_info(rs.camera_info.name)}")
    print(f"Serial:   {device.get_info(rs.camera_info.serial_number)}")
    print(f"Firmware: {device.get_info(rs.camera_info.firmware_version)}")
    print(f"USB:      {usb}")
    print(f"Stream:   color {config.COLOR_WIDTH}x{config.COLOR_HEIGHT} @ {config.COLOR_FPS} fps")
    if usb.startswith("2"):
        print("Warning: USB 2 connection. Use a USB 3 port, or 640x480 @ 30 in config.py.")


def window_closed() -> bool:
    return cv2.getWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1


def main() -> None:
    pipeline, profile = start_camera()
    try:
        print_camera_info(profile)
        print(f"Press '{config.QUIT_KEY}' in the window to quit.")
        cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL)

        while True:
            try:
                frames = pipeline.wait_for_frames(config.FRAME_TIMEOUT_MS)
            except RuntimeError:
                print("No frame from the camera. Stopping.", file=sys.stderr)
                break

            color = frames.get_color_frame()
            if not color:
                continue

            image = np.asanyarray(color.get_data())
            cv2.imshow(config.WINDOW_NAME, image)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(config.QUIT_KEY) or window_closed():
                break
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        print("Camera stopped.")


if __name__ == "__main__":
    main()
