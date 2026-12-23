import numpy as np

from lp_perception.pin import (
    estimate_consensus_top_pin,
    estimate_detection_pin,
    estimate_pin,
)


def test_top_pin_ignores_foot_spread_and_matches_support_contact():
    # Leaning ladder: top at x=0, feet at x=1.4 (GT origin is the top contact).
    z = np.linspace(0.0, 3.0, 40)
    points = np.stack([1.4 * (1 - z / 3.0), np.zeros_like(z), z], axis=1)
    x, y = estimate_pin(points, "top")
    assert abs(x) < 0.3 and abs(y) < 0.05
    low_x, _ = estimate_pin(points, "low")
    assert low_x > 1.0


def test_dense_lidar_pin_wins_over_depth_outliers_beyond_the_front_surface():
    lidar = np.array(
        [
            [-0.1, 0.0, 1.0],
            [0.0, 0.0, 2.0],
            [0.1, 0.0, 3.0],
            [-0.1, 0.1, 3.0],
            [0.1, 0.1, 3.0],
        ]
        * 30
    )
    depth = np.array(
        [
            [0.8, 0.2, 0.0],
            [0.8, 0.2, 1.0],
            [0.8, 0.2, 2.0],
            [0.8, 0.2, 3.0],
        ]
        * 30
    )

    pin = estimate_detection_pin(lidar, depth)

    assert np.allclose(pin, (0.0, 0.0), atol=0.2)


def test_sparse_top_is_not_outweighed_by_dense_lower_returns():
    rng = np.random.default_rng(7)
    lower_z = rng.uniform(0.2, 2.4, 2000)
    lower = np.column_stack(
        [
            rng.normal(0.40, 0.015, len(lower_z)),
            rng.normal(0.0, 0.015, len(lower_z)),
            lower_z,
        ]
    )
    sparse_top = np.array(
        [
            [-0.015, 0.005, 2.90],
            [0.000, -0.005, 2.94],
            [0.015, 0.000, 3.00],
        ]
    )

    cloud = np.vstack([lower, sparse_top])
    reference = np.percentile(cloud[:, 2], 97.0)
    prior = cloud[cloud[:, 2] >= reference - 0.35]

    assert np.allclose(
        estimate_pin(cloud, "top"), np.median(prior[:, :2], axis=0)
    )
    assert estimate_consensus_top_pin([cloud]) is None


def test_single_high_noise_point_does_not_define_top_pin():
    low = np.array([[0.10, 0.03, 2.0 + 0.01 * index] for index in range(8)])
    top = np.array(
        [
            [-0.02, 0.00, 2.85],
            [0.00, 0.01, 2.90],
            [0.02, -0.01, 2.95],
        ]
    )
    noise = np.array([[2.0, -2.0, 4.0]])

    cloud = np.vstack([low, top, noise])

    assert estimate_consensus_top_pin([cloud]) is None


def test_clustered_high_returns_are_provisional_and_not_cross_view_certified():
    rng = np.random.default_rng(3)
    lower = np.column_stack(
        [
            rng.normal(0.0, 0.02, 1000),
            rng.normal(0.0, 0.02, 1000),
            rng.uniform(0.0, 2.4, 1000),
        ]
    )
    clustered_outliers = np.array(
        [
            [2.05, 0.00, 3.00],
            [2.08, 0.01, 3.05],
            [2.03, -0.01, 3.10],
            [2.06, 0.02, 3.15],
        ]
    )
    cloud = np.vstack([lower, clustered_outliers])
    reference = np.percentile(cloud[:, 2], 97.0)
    prior_band = cloud[cloud[:, 2] >= reference - 0.35]

    # The point estimator remains the prior percentile candidate, rather than
    # introducing a new single-view rule with a different cluster failure.
    assert np.allclose(
        estimate_pin(cloud, "top"), np.median(prior_band[:, :2], axis=0)
    )
    assert estimate_consensus_top_pin([cloud]) is None


def test_partial_cloud_reports_only_observed_geometry_without_extrapolation():
    partial = np.array(
        [
            [0.34, 0.02, 1.8],
            [0.31, 0.01, 2.0],
            [0.29, -0.01, 2.2],
            [0.26, 0.00, 2.4],
        ]
    )

    pin = estimate_pin(partial, "top")

    assert 0.25 <= pin[0] <= 0.35
    assert np.isfinite(pin).all()


def test_top_pin_requires_cross_view_consensus_not_point_count():
    base = np.array([[0.3, 0.0, z] for z in np.linspace(0.2, 2.4, 80)])
    first_top = np.array([[0.0, 0.01, 2.8], [0.02, 0.0, 2.9]])
    second_top = np.array([[0.01, -0.01, 2.85], [0.03, 0.01, 3.0]])
    clustered_outlier = np.array(
        [
            [2.04, -0.01, 3.0],
            [2.06, 0.00, 3.05],
            [2.03, 0.02, 3.10],
            [2.07, -0.02, 3.15],
        ]
    )

    assert estimate_consensus_top_pin([np.vstack([base, first_top])]) is None
    assert estimate_consensus_top_pin(
        [np.vstack([base, first_top]), np.vstack([base, second_top])]
    ) is not None
    assert estimate_consensus_top_pin(
        [np.vstack([base, first_top]), clustered_outlier]
    ) is None


def test_partial_unobserved_top_is_reported_as_unreliable():
    partial = np.array(
        [
            [0.34, 0.02, 1.8],
            [0.31, 0.01, 2.0],
            [0.29, -0.01, 2.2],
            [0.26, 0.00, 2.4],
        ]
    )

    assert estimate_consensus_top_pin([partial]) is None


def test_consensus_top_uses_rail_tips_when_support_face_hides_the_center():
    rails = np.array(
        [[0.0, side, z] for side in (-0.25, 0.25) for z in np.linspace(2.6, 3.0, 4)]
    )
    support = np.array(
        [
            [0.45, y, 3.0]
            for y in np.linspace(-0.2, 0.2, 8)
            for _ in range(12)
        ]
    )
    first = np.vstack([rails + [0.01, 0.0, 0.0], support])
    second = np.vstack([rails - [0.01, 0.0, 0.0], support + [-0.01, 0.0, 0.0]])

    pin = estimate_consensus_top_pin([first, second])

    assert pin is not None
    assert np.allclose(pin, (0.0, 0.0), atol=0.08)
