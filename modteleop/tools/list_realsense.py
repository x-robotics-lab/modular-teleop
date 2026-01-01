import pyrealsense2 as rs

# Create a context object. This object owns the handles to all connected RealSense devices
context = rs.context()
devices = context.query_devices()
if len(devices) == 0:
    print("No RealSense device connected.")
else:
    for device in devices:
        serial_number = device.get_info(rs.camera_info.serial_number)
        print("Connected device serial number:", serial_number)
