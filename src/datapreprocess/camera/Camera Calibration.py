import pyzed.sl as sl

cam = sl.Camera()
init = sl.InitParameters()
init.camera_resolution = sl.RESOLUTION.HD1080
cam.open(init)

calib = cam.get_camera_information().camera_configuration.calibration_parameters
print("Left focal length:", calib.left_cam.fx, calib.left_cam.fy)
print("Left principal point:", calib.left_cam.cx, calib.left_cam.cy)
print("Baseline (mm):", calib.get_camera_baseline())
print("Left distortion:", calib.left_cam.disto)
cam.close()