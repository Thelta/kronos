from __future__ import annotations

import cv2
import numpy as np
import unittest

from kronos_analyzer.cost_bar_recognition import CostBarConfig, read_cost_bar


def _render_bar(
    *,
    canvas_size: tuple[int, int],
    origin: tuple[int, int],
    capacity: float,
    cost: float,
    pitch: int = 48,
    height: int = 30,
    edge_blue: bool = False,
) -> np.ndarray:
    canvas_height, canvas_width = canvas_size
    image = np.full((canvas_height, canvas_width, 3), (38, 42, 47), dtype=np.uint8)
    left, top = origin
    width = int(round(capacity * pitch))
    if edge_blue:
        cv2.rectangle(
            image,
            (0, max(0, top - 5)),
            (left + width, min(canvas_height - 1, top + height + 5)),
            (72, 50, 22),
            -1,
        )
    polygon = np.array(
        [[left + 3, top], [left + width, top], [left + width - 3, top + height], [left, top + height]],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(image, polygon, (72, 50, 22))
    magnitude = abs(cost)
    fill_front = int(round(left + magnitude * pitch))
    fill_polygon = np.array(
        [[left + 3, top], [fill_front, top], [fill_front, top + height], [left, top + height]],
        dtype=np.int32,
    )
    if magnitude > 0:
        fill_color = (5, 165, 245) if cost < 0 else (245, 165, 5)
        cv2.fillConvexPoly(image, fill_polygon, fill_color)
    for index in range(1, int(np.ceil(capacity))):
        x = left + index * pitch
        if x >= left + width:
            break
        cv2.line(image, (x + 3, top), (x, top + height), (52, 39, 24), 3)
    return image


class CostBarRecognitionTests(unittest.TestCase):
    def test_reads_arbitrarily_positioned_segmented_bars(self) -> None:
        cases = [
            ((100, 420), (37, 19), 10.0, 3.7, 32),
            ((180, 900), (151, 101), 10.5, 4.5, 48),
            ((160, 940), (83, 44), 11.0, 9.2, 60),
        ]
        for canvas_size, origin, capacity, cost, pitch in cases:
            with self.subTest(capacity=capacity, cost=cost, origin=origin, pitch=pitch):
                reading = read_cost_bar(
                    _render_bar(
                        canvas_size=canvas_size,
                        origin=origin,
                        capacity=capacity,
                        cost=cost,
                        pitch=pitch,
                    )
                )

                self.assertIsNotNone(reading)
                assert reading is not None
                self.assertEqual(reading.capacity, capacity)
                self.assertEqual(reading.cost, cost)
                self.assertEqual(reading.cost, round(reading.cost, 1))

    def test_reads_zero_without_mistaking_navy_shading_for_fill(self) -> None:
        reading = read_cost_bar(
            _render_bar(
                canvas_size=(130, 720),
                origin=(91, 62),
                capacity=10.5,
                cost=0.0,
            )
        )

        self.assertIsNotNone(reading)
        assert reading is not None
        self.assertEqual(reading.capacity, 10.5)
        self.assertEqual(reading.cost, 0.0)

    def test_edge_connected_blue_scenery_uses_fill_as_grid_origin(self) -> None:
        reading = read_cost_bar(
            _render_bar(
                canvas_size=(100, 650),
                origin=(10, 34),
                capacity=10.0,
                cost=2.9,
                pitch=65,
                edge_blue=True,
            )
        )

        self.assertIsNotNone(reading)
        assert reading is not None
        self.assertEqual(reading.color_state, "nonnegative")
        self.assertEqual(reading.cost, 2.9)

    def test_orange_fill_produces_a_negative_cost(self) -> None:
        reading = read_cost_bar(
            _render_bar(
                canvas_size=(100, 650),
                origin=(10, 34),
                capacity=10.0,
                cost=-2.25,
                pitch=65,
                edge_blue=True,
            )
        )

        self.assertIsNotNone(reading)
        assert reading is not None
        self.assertEqual(reading.color_state, "negative")
        self.assertEqual(reading.cost, -2.3)

    def test_rejects_blue_rectangle_without_repeated_segments(self) -> None:
        image = np.full((100, 640, 3), (40, 42, 45), dtype=np.uint8)
        cv2.rectangle(image, (30, 25), (610, 70), (72, 50, 22), -1)

        self.assertIsNone(read_cost_bar(image))

    def test_validates_bgr_uint8_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "uint8 BGR"):
            read_cost_bar(np.zeros((40, 100), dtype=np.uint8), CostBarConfig())


if __name__ == "__main__":
    unittest.main()
