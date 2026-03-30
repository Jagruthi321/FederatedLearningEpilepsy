import argparse
import os
from pathlib import Path

import numpy as np


def _resolve_path(preferred: str, fallback: str) -> str:
    return preferred if Path(preferred).exists() else fallback


def _load_npz_x(npz_path: str) -> np.ndarray:
    data = np.load(npz_path)
    return data["X"]  # (N, C, T)


def _compute_channel_correlation(X: np.ndarray) -> np.ndarray:
    """
    X: (N, C, T) -> corr matrix (C, C)
    """
    N, C, T = X.shape
    X_flat = X.transpose(1, 0, 2).reshape(C, N * T)  # (C, N*T)
    X_flat = np.nan_to_num(X_flat, nan=0.0, posinf=0.0, neginf=0.0)
    corr = np.corrcoef(X_flat)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    return corr.astype(np.float32, copy=False)


def _adjacency_from_corr(
    corr: np.ndarray,
    top_k: int,
    threshold: float | None,
) -> np.ndarray:
    """
    Build adjacency from absolute correlations, keeping top-k per row.
    """
    C = corr.shape[0]
    A = np.abs(corr).astype(np.float32, copy=False)

    if threshold is not None:
        A = np.where(A >= threshold, A, 0.0)

    if top_k is not None and top_k > 0:
        for i in range(C):
            row = A[i]
            if np.all(row == 0):
                continue
            idx = np.argsort(row)[::-1]
            keep = idx[: min(top_k, C)]
            mask = np.zeros_like(row, dtype=bool)
            mask[keep] = True
            A[i] = np.where(mask, row, 0.0)

    A = 0.5 * (A + A.T)  # symmetrize
    np.fill_diagonal(A, 1.0)  # self loops
    return A


def _compute_simple_node_features(X: np.ndarray) -> np.ndarray:
    """
    Node features: mean absolute activation per channel.
    returns: (C, 1)
    """
    # (N, C, T) -> mean over windows/time
    feat = np.mean(np.abs(X), axis=(0, 2)).reshape(-1, 1)
    return feat.astype(np.float32, copy=False)


def build_graph_for_client(
    client_id: str,
    processed_base_dir: str,
    top_k: int,
    threshold: float | None,
    overwrite: bool,
):
    client_dir = os.path.join(processed_base_dir, client_id)
    if not os.path.isdir(client_dir):
        raise FileNotFoundError(f"Client folder not found: {client_dir}")

    out_adjacency = os.path.join(client_dir, "adjacency.npy")
    out_features = os.path.join(client_dir, "node_features.npy")

    if not overwrite and os.path.exists(out_adjacency) and os.path.exists(out_features):
        print(f"[{client_id}] Graph already exists, skipping.")
        return

    npz_files = sorted(
        [
            f
            for f in os.listdir(client_dir)
            if f.endswith(".npz") and not f.startswith(client_id + ".") and f != f"{client_id}.npz"
        ]
    )
    if not npz_files:
        raise FileNotFoundError(f"No NPZ files found for {client_id} under {client_dir}")

    X_list = []
    for f in npz_files:
        X = _load_npz_x(os.path.join(client_dir, f))
        X_list.append(X)
        print(f"[{client_id}] loaded {f} | X={X.shape}")

    X_cat = np.concatenate(X_list, axis=0)  # (N_total, C, T)
    _, C, _ = X_cat.shape

    corr = _compute_channel_correlation(X_cat)
    A = _adjacency_from_corr(corr, top_k=top_k, threshold=threshold)
    node_features = _compute_simple_node_features(X_cat)

    if A.shape != (C, C):
        raise RuntimeError(f"Adjacency shape mismatch: expected ({C},{C}) got {A.shape}")
    if node_features.shape != (C, 1):
        raise RuntimeError(f"Node feature shape mismatch: expected ({C},1) got {node_features.shape}")

    np.save(out_adjacency, A)
    np.save(out_features, node_features)

    print(f"[{client_id}] Saved adjacency -> {out_adjacency}")
    print(f"[{client_id}] Saved node_features -> {out_features}")


def main():
    parser = argparse.ArgumentParser(description="Phase 5: build per-client adjacency graphs.")
    parser.add_argument("--clients", type=str, nargs="*", default=None, help="Client IDs. If omitted, uses all folders in processed_dir.")
    parser.add_argument(
        "--processed_dir",
        type=str,
        default=_resolve_path("processed_data", "data/processed"),
    )
    parser.add_argument("--top_k", type=int, default=5, help="Keep top-k abs correlations per node.")
    parser.add_argument("--threshold", type=float, default=None, help="Optional abs correlation threshold.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing graph files.")
    args = parser.parse_args()

    processed_base_dir = args.processed_dir
    if not os.path.isdir(processed_base_dir):
        raise FileNotFoundError(f"processed_dir not found: {processed_base_dir}")

    if args.clients is None or len(args.clients) == 0:
        clients = sorted([d for d in os.listdir(processed_base_dir) if os.path.isdir(os.path.join(processed_base_dir, d))])
    else:
        clients = args.clients

    print(f"Building graphs for: {clients}")
    for client_id in clients:
        build_graph_for_client(
            client_id=client_id,
            processed_base_dir=processed_base_dir,
            top_k=args.top_k,
            threshold=args.threshold,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()

