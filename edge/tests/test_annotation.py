import unittest

from evaluate_reviewed_grass import match_boxes
from finalize_grass_annotations import iou, yolo_line


class AnnotationTests(unittest.TestCase):
    def test_yolo_normalization(self):
        self.assertEqual(yolo_line([10, 20, 30, 40], 100, 100),
                         "0 0.200000 0.300000 0.200000 0.200000")

    def test_one_to_one_iou_matching(self):
        truth = [[10, 10, 30, 30]]
        predictions = [[10, 10, 30, 30], [11, 11, 29, 29]]
        self.assertEqual(iou(truth[0], predictions[0]), 1.0)
        self.assertEqual(match_boxes(predictions, truth), 1)
        self.assertEqual(match_boxes([[40, 40, 50, 50]], truth), 0)


if __name__ == "__main__":
    unittest.main()
