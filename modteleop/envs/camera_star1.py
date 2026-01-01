import cv2
import time
import numpy as np


class Camera(object):
    def __init__(self):
        import pyrealsense2 as rs
        # setup head camera
        _head_camera_serial = "311322302130"
        self._head_camera_pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(_head_camera_serial)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        self._head_camera_pipeline.start(config)

        print('warmup camera...')
        for i in range(50):
            self.get_image()
            time.sleep(0.05)

    def get_image(self):
        # head color and depth
        frames = self._head_camera_pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()

        head_image = np.asanyarray(color_frame.get_data())
        head_depth = np.asanyarray(depth_frame.get_data())

        head_image = cv2.resize(head_image, (0, 0), fx=0.5, fy=0.5)
        head_depth = cv2.resize(head_depth, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST)
        return head_image, head_depth

    def close(self):
        """Properly stop all camera pipelines."""
        print("Stopping camera pipelines...")
        self._head_camera_pipeline.stop()
        print("All camera pipelines stopped.")

    def __del__(self):
        # Ensure that if the object is garbage collected, pipelines are stopped
        try:
            self.close()
        except Exception as e:
            print(f"Exception during camera cleanup: {e}")
