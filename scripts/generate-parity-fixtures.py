#!/usr/bin/env python3
"""Generate golden PyTorch CPU parity fixtures directly from upstream zhojyu/nedo.

Run via:
  uv run --with torch --with numpy scripts/generate-parity-fixtures.py \
      --upstream /path/to/upstream/nedo --out tests/fixtures/gnn-parity.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


def run_detailed_forward(net, gradient, history, pinned, graph):
    """Run exact LearnedOptimizer forward pass while capturing intermediate tensors."""
    from nedo.nn.network import MIN_LOG_SCALE, node_features

    features, raw_gradient = node_features(gradient=gradient, history=history, pinned=pinned)
    flat_f = features.flatten(0, 1)
    h0 = net.input_encoder(flat_f)
    block0 = net.blocks[0]
    v = block0.norm1(h0)
    mean = graph.neighbor_mean(v)
    r = h0 + block0.projection(mean)
    x = r + block0.mlp(block0.norm2(r))
    normalized = net.output_norm(x)
    direction = torch.tanh(net.direction_head(normalized))
    pooled = normalized.mean(dim=0, keepdim=True)
    controller = net.scale_controller(pooled)
    log_scale = (history.log_scale + controller.unsqueeze(0)).clamp_min(MIN_LOG_SCALE)
    update = log_scale.exp() * direction.unsqueeze(0)

    # Cross-check against net.forward() directly
    ref_update, ref_hist = net(gradient=gradient, history=history, pinned=pinned, graph=graph)
    assert torch.allclose(update, ref_update, atol=1e-7, rtol=1e-6)
    assert torch.allclose(log_scale, ref_hist.log_scale, atol=1e-7, rtol=1e-6)

    return {
        "features": flat_f.tolist(),
        "h0_sample": h0[:, :8].tolist(),
        "v_sample": v[:, :8].tolist(),
        "mean_sample": mean[:, :8].tolist(),
        "normalized_sample": normalized[:, :8].tolist(),
        "pooled": pooled[0].tolist(),
        "direction": direction.tolist(),
        "log_scale": log_scale[0, 0].tolist(),
        "update": update[0].tolist(),
    }, ref_hist


def build_edges_with_loops(undirected_edges: list[tuple[int, int]], n_verts: int) -> torch.Tensor:
    e = torch.tensor(undirected_edges, dtype=torch.long)
    loops = torch.arange(n_verts, dtype=torch.long).expand(2, -1)
    return torch.cat((e.T, e.T.flip(0), loops), dim=1)


def load_upstream_nn(upstream: Path):
    """Load upstream nedo/state.py and nedo/nn/network.py directly without triggering warp imports."""
    import importlib.util
    import types

    nedo_pkg = types.ModuleType("nedo")
    nedo_pkg.__path__ = [str((upstream / "nedo").resolve())]
    sys.modules["nedo"] = nedo_pkg

    nn_pkg = types.ModuleType("nedo.nn")
    nn_pkg.__path__ = [str((upstream / "nedo" / "nn").resolve())]
    sys.modules["nedo.nn"] = nn_pkg

    for mod_name, rel_path in [("nedo.state", "nedo/state.py"), ("nedo.nn.network", "nedo/nn/network.py")]:
        spec = importlib.util.spec_from_file_location(mod_name, upstream / rel_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
    return sys.modules["nedo.nn.network"], sys.modules["nedo.state"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True, help="Path to cloned zhojyu/nedo")
    parser.add_argument("--out", type=Path, default=Path("tests/fixtures/gnn-parity.json"))
    args = parser.parse_args()

    network_mod, state_mod = load_upstream_nn(args.upstream)
    LearnedOptimizer = network_mod.LearnedOptimizer
    MeshGraph = network_mod.MeshGraph
    History = state_mod.History

    ckpt = torch.load(args.upstream / "checkpoints/2026-12-05.pt", map_location="cpu", weights_only=True)
    net = LearnedOptimizer(**ckpt["config"]["network"]).eval()
    net.load_state_dict(ckpt["network"])

    rng = np.random.default_rng(20261205)

    # Case 1: 3x3 cloth grid (9 vertices, 12 undirected edges + 4 diagonals = 16 edges), 2 pinned corners, 3 sequential iterations
    grid_edges = []
    for r in range(3):
        for c in range(3):
            v = r * 3 + c
            if c + 1 < 3:
                grid_edges.append((v, v + 1))
            if r + 1 < 3:
                grid_edges.append((v, v + 3))
            if r + 1 < 3 and c + 1 < 3:
                grid_edges.append((v, v + 4))
    graph1 = MeshGraph.build(build_edges_with_loops(grid_edges, 9), 9)
    pinned1 = torch.tensor([True, False, True, False, False, False, False, False, False])
    hist1 = net.initial_history(torch.zeros(1, 9, 3))
    iters1 = []
    with torch.no_grad():
        for k in range(3):
            grad = torch.tensor(rng.normal(0.0, 0.5 * (10.0 ** (k - 1)), size=(1, 9, 3)), dtype=torch.float32)
            out, hist1 = run_detailed_forward(net, grad, hist1, pinned1, graph1)
            # Simulate DAT truncating vertex 4 by 0.5 to verify history update coupling
            if k == 1:
                upd_mod = hist1.last_update.clone()
                upd_mod[0, 4] *= 0.5
                hist1 = History(hist1.last_gradient, upd_mod, hist1.log_scale)
            iters1.append({
                "gradient": grad[0].tolist(),
                "accepted_scale_v4": 0.5 if k == 1 else 1.0,
                "expected": out,
            })

    # Case 2: Single tetrahedron (4 vertices, complete K4 graph = 6 edges), no pins, large stiffness gradients (~1e3)
    tet_edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    graph2 = MeshGraph.build(build_edges_with_loops(tet_edges, 4), 4)
    pinned2 = torch.zeros(4, dtype=torch.bool)
    hist2 = net.initial_history(torch.zeros(1, 4, 3))
    iters2 = []
    with torch.no_grad():
        for k in range(2):
            grad = torch.tensor(rng.normal(0.0, 250.0, size=(1, 4, 3)), dtype=torch.float32)
            out, hist2 = run_detailed_forward(net, grad, hist2, pinned2, graph2)
            iters2.append({"gradient": grad[0].tolist(), "expected": out})

    # Case 3: Edge case — zero gradient & all-but-one pinned (tests TINY clamping & overflow safety)
    graph3 = MeshGraph.build(build_edges_with_loops([(0, 1), (1, 2)], 3), 3)
    pinned3 = torch.tensor([True, False, True])
    hist3 = net.initial_history(torch.zeros(1, 3, 3))
    with torch.no_grad():
        grad3 = torch.zeros(1, 3, 3, dtype=torch.float32)
        out3, _ = run_detailed_forward(net, grad3, hist3, pinned3, graph3)

    payload = {
        "upstream_commit": "df8f8945dabcc45cb35e5b664cddb71f00b40c61",
        "checkpoint": "2026-12-05.pt",
        "cases": [
            {
                "name": "cloth_3x3_pinned_3iters",
                "num_vertices": 9,
                "undirected_edges": grid_edges,
                "pinned": pinned1.tolist(),
                "iterations": iters1,
            },
            {
                "name": "tet_k4_large_grad_2iters",
                "num_vertices": 4,
                "undirected_edges": tet_edges,
                "pinned": pinned2.tolist(),
                "iterations": iters2,
            },
            {
                "name": "zero_grad_near_all_pinned",
                "num_vertices": 3,
                "undirected_edges": [(0, 1), (1, 2)],
                "pinned": pinned3.tolist(),
                "iterations": [{"gradient": grad3[0].tolist(), "expected": out3}],
            },
        ],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote PyTorch parity fixtures to {args.out}")


if __name__ == "__main__":
    main()
