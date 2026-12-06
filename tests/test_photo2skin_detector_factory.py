from slskin_core.photo2skin.detector_factory import create_landmark_detector
from slskin_core.photo2skin.landmark_detector import HeuristicLandmarkDetector


def test_detector_factory_can_force_heuristic_backend():
    detector = create_landmark_detector(prefer_ml=False)
    assert isinstance(detector, HeuristicLandmarkDetector)
