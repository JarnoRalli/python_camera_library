import numpy as np
import pytest

from python_camera_library import (
    homography,
    omnidirectional_camera,
    rectilinear_camera,
    utils,
)
from python_camera_library.fisheye_camera import equisolid


def test_equisolid_camera() -> None:
    focal_length = 100.0
    r = 50.0
    rd = equisolid.r_to_rd(focal_length=focal_length, r=r)
    r_back = equisolid.rd_to_r(focal_length=focal_length, rd=rd)
    assert r == pytest.approx(r_back, abs=1e-5)

    points = np.array([[100.0, 200.0], [150.0, 250.0]])
    image_size = (400, 400)
    transformed = equisolid.points_to_equisolid(points, image_size, focal_length)
    assert transformed.shape == points.shape


def test_rectilinear_camera() -> None:
    K = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1]])
    points3D = np.array([[0.0, 1.0, -1.0], [0.0, 1.0, 2.0], [10.0, 15.0, 20.0]])
    image_size = (480, 640)

    pts3D_out, uv, _, depth = rectilinear_camera.forwardprojectK(points3D, K, image_size)
    assert pts3D_out.shape == points3D.shape
    assert uv.shape[0] == 3
    assert depth is not None and depth.shape[0] == image_size[0]

    back_pts = rectilinear_camera.backproject(uv, K)
    assert back_pts.shape == points3D.shape


def test_omnidirectional_camera() -> None:
    image_shape = (480, 640, 3)
    center = (320.0, 240.0)
    focal_length = 200.0
    model_coefficients = np.array([730.0, 315.0, -177.0, -352.0, -678.0, -615.0, -262.0, -42.0])

    x, y = omnidirectional_camera.omnidirectional_to_perspective_lut(image_shape, center, focal_length, model_coefficients)
    assert x.shape == (480, 640)
    assert y.shape == (480, 640)


def test_homography_additional() -> None:
    K = np.array([[100, 0, 150], [0, 100, 150], [0, 0, 1]])
    points3D_obj = np.array([[0, 10, 0, 10], [0, 0, 10, 10], [0, 0, 0, 0]])
    points3D_h = np.copy(points3D_obj)
    points3D_h[-1, :] = np.ones([1, 4])

    uv = np.array([[150, 250, 150, 250], [150, 150, 250, 250], [1, 1, 1, 1]])
    H = homography.dlt_homography(points3D_h, uv)
    assert H.shape == (3, 3)

    R_, t_ = homography.extract_transformation(K, H)
    assert R_.shape == (3, 3)
    assert t_.shape == (3, 1)


def test_equisolid_image_mapping() -> None:
    import numpy as np

    dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
    res_img, scaling = equisolid.rectilinear_image_to_equisolid(dummy_img, focal_length=50.0, scale=True)
    assert res_img.shape == dummy_img.shape

    back_img = equisolid.equisolid_image_to_rectilinear(res_img, focal_length=50.0, scaling_factor=scaling)
    assert back_img.shape == dummy_img.shape


def test_rectilinear_advanced_functions() -> None:
    K = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1]])
    P = np.hstack((K, np.zeros((3, 1))))
    points3D = np.array([[0.0, 1.0, -1.0], [0.0, 1.0, 2.0], [10.0, 15.0, 20.0]])
    image_size = (480, 640)
    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)

    proj_img, uv, rgb, _ = rectilinear_camera.forwardprojectP(points3D, P, image_size, dummy_img)
    assert proj_img.shape == points3D.shape

    depth_map = np.full((480, 640), 10.0, dtype=np.float64)
    XYZ, uv_d, RGB_d = rectilinear_camera.depthMapTo3D(depth_map, K, dummy_img)
    assert XYZ.shape[0] == 3


def test_homography_transformation_scale() -> None:
    K = np.array([[100, 0, 150], [0, 100, 150], [0, 0, 1]])
    R = np.eye(3)
    t = np.array([[0.0], [0.0], [1.0]])
    uv = np.array([[150.0], [150.0], [1.0]])
    x = np.array([[0.0], [0.0], [10.0]])
    s = homography.transformation_scale(K, R, t, uv, x)
    assert isinstance(s, float) or isinstance(s, np.floating)


def test_utils_transform() -> None:
    T = np.eye(4)
    pts = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]).T
    res = utils.transform(T, pts)
    assert res.shape == pts.shape


def test_utils_rot_and_concat() -> None:
    R = utils.rotation(0.1, 0.2, 0.3)
    t = np.array([[1.0], [2.0], [3.0]])
    Rt = utils.concatenateRt(R, t)
    assert Rt.shape == (4, 4)
