# Examples

This directory contains executable example scripts demonstrating various features of the `python_camera_library`.

All test assets in `test_data/` are tracked directly in Git, meaning examples work out-of-the-box upon cloning.

## 1. Available Examples

1. **Homography Test** (`homography_example.py`)
   - Computes DLT homography between 3D object points and camera projections, extracts rotation and translation, and verifies scale estimation.
   - Run: `python homography_example.py`

2. **Omnidirectional / Fisheye Perspective Remap** (`omnidirectional_example.py`)
   - Uses an omnidirectional camera model to generate a lookup table and perspective-corrects a fisheye image.
   - Run: `python omnidirectional_example.py`

3. **Stereo Camera Depth to Point Cloud** (`stereo_camera_example.py`)
   - Reads rectified camera parameters and an OpenEXR depth map, converts depth to a 3D point cloud, and visualizes it via Open3D (`stereo_camera.ply`).
   - Run: `python stereo_camera_example.py`

4. **KITTI Dataset Integration** (`kitti_example.py`)
   - Loads KITTI calibration matrices, Velodyne LiDAR point clouds, and camera images to demonstrate multi-sensor transformations.
   - **Intent of the Example:** To demonstrate how to read sensor calibration parameters, apply rigid-body transformations between different sensor frames (Velodyne LiDAR to Camera 0, and Camera 0 to Camera 2), and forward-project 3D point clouds onto 2D camera images (yielding colored 3D point clouds and depth maps).
   - **Note on Coordinate Frames & PLY Files:** The generated PLY files use different local sensor coordinate frames:
     - `3d_lidar.ply`: Raw Velodyne LiDAR coordinate frame ($X$-forward, $Y$-left, $Z$-up).
     - `3d_cam0.ply` / `3d_cam2.ply`: Transformed into the respective camera coordinate frames ($X$-right, $Y$-down, $Z$-forward).
     - *Visualizing together:* Because these PLY files are saved in their respective native sensor frames, loading `3d_lidar.ply` and `3d_cam2.ply` simultaneously in a viewer like Open3D will appear orthogonal (rotated) relative to each other until transformed into a common reference frame using the KITTI extrinsic calibration matrices (`R` and `T`).
   - Run: `python kitti_example.py`
