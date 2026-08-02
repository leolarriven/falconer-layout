"""Tests for falconer-layout core functions."""

import numpy as np
import networkx as nx
import pytest

from falconer.criterion import falconer_criterion, s_energy
from falconer.dimension import fractal_dimension
from falconer.layouts import LAYOUTS, spring_layout, mds_layout, spectral_layout
from falconer.metrics import pairwise_distances
from falconer.intrinsic import (
    twonn_intrinsic_dimension,
    l2n2_intrinsic_dimension,
    can_satisfy_falconer_2d,
)
from falconer.discrepancy import star_discrepancy
from falconer.diffusion import diffusion_layout, optimal_diffusion_scale

# Only layouts that survive the ablation (no ph_guided, no curvature, etc.)
AVAILABLE_LAYOUTS = [name for name in ("spring", "mds", "spectral", "diffusion")
                     if name in LAYOUTS]


# ---------------------------------------------------------------------------
# 1. fractal_dimension
# ---------------------------------------------------------------------------

class TestFractalDimension:
    def test_random_cloud_has_higher_dim_than_line(self):
        """2D random cloud should have higher box-counting dim than a 1D line."""
        rng = np.random.default_rng(42)
        cloud = rng.random((500, 2))
        line = np.column_stack([rng.random(500), np.zeros(500)])
        dim_cloud, _, _ = fractal_dimension(cloud, d=2)
        dim_line, _, _ = fractal_dimension(line, d=2)
        assert dim_cloud > dim_line, (
            f"Cloud dim ({dim_cloud:.3f}) should exceed line dim ({dim_line:.3f})"
        )

    def test_cloud_dim_above_threshold(self):
        rng = np.random.default_rng(42)
        pts = rng.random((500, 2))
        dim, log_eps, log_counts = fractal_dimension(pts, d=2)
        assert dim > 1.0, f"Random 2D cloud dim should exceed 1.0, got {dim}"
        assert len(log_eps) > 0

    def test_line_dim_below_threshold(self):
        rng = np.random.default_rng(42)
        pts = np.column_stack([rng.random(500), np.zeros(500)])
        dim, _, _ = fractal_dimension(pts, d=2)
        assert dim < 1.2, f"Line dim should be below 1.2, got {dim}"


# ---------------------------------------------------------------------------
# 2. evaluate_layout — all surviving layouts produce (N, 2) arrays
# ---------------------------------------------------------------------------

class TestEvaluateLayout:
    """Each registered layout must return (N, 2) positions."""

    @pytest.fixture
    def G(self):
        return nx.barabasi_albert_graph(50, 3, seed=42)

    @pytest.mark.parametrize("layout", AVAILABLE_LAYOUTS)
    def test_shape(self, G, layout):
        kwargs = {"seed": 42} if layout in ("spring",) else {}
        if layout == "diffusion":
            fn = LAYOUTS[layout]
            pos = fn(G, **kwargs)
        else:
            fn = LAYOUTS[layout]
            pos = fn(G, **kwargs)
        assert pos.shape == (50, 2), f"layout={layout} produced shape {pos.shape}"


# ---------------------------------------------------------------------------
# 3. falconer_criterion — keys + grid spectral passes
# ---------------------------------------------------------------------------

class TestFalconerCriterion:
    def test_returns_expected_keys(self):
        pts = np.random.default_rng(7).random((60, 2))
        result = falconer_criterion(pts, d=2)
        assert set(result.keys()) == {"dim_h", "threshold", "passes", "ratio"}

    def test_grid_spectral_passes(self):
        G = nx.convert_node_labels_to_integers(nx.grid_2d_graph(10, 10))
        pos = spectral_layout(G)
        result = falconer_criterion(pos, d=2)
        assert result["passes"], (
            f"Grid spectral should pass Falconer, got dim_H={result['dim_h']}"
        )

    def test_ratio_consistency(self):
        pts = np.random.default_rng(0).random((80, 2))
        result = falconer_criterion(pts, d=2)
        assert result["ratio"] == pytest.approx(result["dim_h"] / result["threshold"])


# ---------------------------------------------------------------------------
# 4. invalid layout raises ValueError
# ---------------------------------------------------------------------------

def test_invalid_layout_raises():
    G = nx.cycle_graph(10)
    from falconer import evaluate_layout
    with pytest.raises(ValueError, match="Unknown layout"):
        evaluate_layout(G, layout="nonexistent")


# ---------------------------------------------------------------------------
# 5. diffusion_layout
# ---------------------------------------------------------------------------

class TestDiffusionLayout:
    def test_runs_and_returns_positions(self):
        G = nx.barabasi_albert_graph(60, 3, seed=10)
        pos = diffusion_layout(G, t=1.0, dim=2)
        assert pos.shape == (60, 2)

    def test_different_t_gives_different_positions(self):
        G = nx.barabasi_albert_graph(50, 3, seed=10)
        pos_small = diffusion_layout(G, t=0.1, dim=2)
        pos_large = diffusion_layout(G, t=5.0, dim=2)
        assert not np.allclose(pos_small, pos_large), (
            "Different t values should produce different embeddings"
        )

    def test_optimal_diffusion_scale(self):
        G = nx.barabasi_albert_graph(60, 3, seed=10)
        best_t = optimal_diffusion_scale(G, dim=2, t_range=(0.1, 5.0), n_t=10)
        assert 0.1 <= best_t <= 5.0


# ---------------------------------------------------------------------------
# 6. intrinsic dimension estimators
# ---------------------------------------------------------------------------

class TestIntrinsicDimension:
    def test_twonn_on_grid_graph(self):
        G = nx.grid_2d_graph(15, 15)
        G = nx.convert_node_labels_to_integers(G)
        d_int = twonn_intrinsic_dimension(G, k=20)
        assert d_int > 0, "Grid graph intrinsic dimension should be positive"

    def test_l2n2_on_2d_cloud(self):
        rng = np.random.default_rng(42)
        pts = rng.random((150, 2))
        d_int = l2n2_intrinsic_dimension(pts)
        assert d_int > 1.0, f"2D cloud intrinsic dim should be ~2, got {d_int}"

    def test_l2n2_on_1d_line(self):
        rng = np.random.default_rng(42)
        pts = np.column_stack([rng.random(150), np.zeros(150)])
        d_int = l2n2_intrinsic_dimension(pts)
        assert d_int < 1.5, f"1D line intrinsic dim should be ~1, got {d_int}"


# ---------------------------------------------------------------------------
# 7. star_discrepancy
# ---------------------------------------------------------------------------

class TestStarDiscrepancy:
    def test_uniform_has_low_discrepancy(self):
        rng = np.random.default_rng(42)
        uniform = rng.random((200, 2))
        d_uni = star_discrepancy(uniform)
        assert 0.0 <= d_uni < 1.0

    def test_clustered_has_higher_discrepancy(self):
        """Points clustered in one corner should have higher discrepancy."""
        rng = np.random.default_rng(42)
        clustered = rng.random((200, 2)) * 0.2  # all in [0, 0.2]^2
        uniform = rng.random((200, 2))
        d_clust = star_discrepancy(clustered)
        d_uni = star_discrepancy(uniform)
        assert d_clust > d_uni, (
            f"Clustered ({d_clust:.4f}) should have higher discrepancy "
            f"than uniform ({d_uni:.4f})"
        )


# ---------------------------------------------------------------------------
# 8. s_energy
# ---------------------------------------------------------------------------

def test_s_energy_finite_for_uniform_cloud():
    rng = np.random.default_rng(42)
    pts = rng.random((100, 2))
    e = s_energy(pts, s=1.5, d=2)
    assert np.isfinite(e), f"s-energy should be finite, got {e}"
    assert e > 0


# ---------------------------------------------------------------------------
# 9. can_satisfy_falconer_2d
# ---------------------------------------------------------------------------

def test_can_satisfy_falconer_2d_keys():
    G = nx.barabasi_albert_graph(80, 3, seed=42)
    result = can_satisfy_falconer_2d(G)
    assert set(result.keys()) == {"d_int", "feasible_2d", "feasible_3d", "suggestion"}
    assert isinstance(result["d_int"], (int, float))
    assert isinstance(result["feasible_2d"], bool)
    assert isinstance(result["feasible_3d"], bool)
    assert isinstance(result["suggestion"], str)
