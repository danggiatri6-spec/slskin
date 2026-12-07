import pytest

from slskin_client.ui.viewport3d import _validate_domain_face_ranges


def test_domain_face_ranges_accept_disjoint_native_sl_domains():
    assert _validate_domain_face_ranges(
        {"head": (0, 12), "upper_body": (12, 28), "lower_body": (28, 40)},
        40,
    ) == {"head": (0, 12), "upper_body": (12, 28), "lower_body": (28, 40)}


@pytest.mark.parametrize(
    ("ranges", "face_count"),
    [
        ({"head": (-1, 4)}, 10),
        ({"head": (0, 11)}, 10),
        ({"head": (4, 4)}, 10),
        ({"head": (0, 6), "upper_body": (5, 9)}, 10),
    ],
)
def test_domain_face_ranges_reject_invalid_or_overlapping_ranges(ranges, face_count):
    with pytest.raises(ValueError):
        _validate_domain_face_ranges(ranges, face_count)
