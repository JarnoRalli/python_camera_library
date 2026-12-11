import pytest

from python_camera_library.fisheye_camera import equidistant


def test_equidistant_camera() -> None:
    focal_length = 10
    r = 10
    # Test projecting distance r (defined in rectilinear camera) to rd (defined in equidistant camera) and back to r
    assert r == pytest.approx(
        equidistant.rd_to_r(
            focal_length=focal_length,
            rd=equidistant.r_to_rd(focal_length=focal_length, r=r),
        ),
        0.000001,
    )


def test_equidistant_image_mapping() -> None:
    import numpy as np

    dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
    res_img, scaling = equidistant.rectilinear_image_to_equidistant(dummy_img, focal_length=50.0, scale=True)
    assert res_img.shape == dummy_img.shape

    back_img = equidistant.equidistant_image_to_rectilinear(res_img, focal_length=50.0, scaling_factor=scaling)
    assert back_img.shape == dummy_img.shape
