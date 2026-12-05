"""
CSC3034 Computational Intelligence - Assignment 2
Component: Hybrid Neuro-Fuzzy Supervisor Visualization (Report Section 2.2)
Generates fuzzy membership functions and Mamdani supervisory blending surface via scikit-fuzzy.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import skfuzzy as fuzz


def membership_curb(d: np.ndarray):
    return {
        "critical": fuzz.trapmf(d, [0.0, 0.0, 0.25, 0.55]),
        "caution": fuzz.trimf(d, [0.35, 0.80, 1.25]),
        "safe": fuzz.trapmf(d, [1.00, 1.35, 2.00, 2.00]),
    }


def membership_speed(v: np.ndarray):
    return {
        "low": fuzz.trapmf(v, [0.0, 0.0, 3.0, 6.0]),
        "moderate": fuzz.trimf(v, [4.0, 7.5, 11.0]),
        "high": fuzz.trapmf(v, [9.0, 12.0, 15.0, 15.0]),
    }


def membership_authority(w: np.ndarray):
    return {
        "override": fuzz.trimf(w, [0.0, 0.10, 0.35]),
        "blend": fuzz.trimf(w, [0.25, 0.55, 0.80]),
        "full_trust": fuzz.trimf(w, [0.70, 0.92, 1.00]),
    }


def mamdani_authority(curb_val: float, speed_val: float, w_univ: np.ndarray, w_mfs: dict) -> float:
    """Evaluates the 7-rule Mamdani fuzzy inference system and returns centroid-defuzzified w_CNN in [0, 1]."""
    # Step 1: Fuzzify crisp lateral curb clearance (m) and vehicle speed (m/s)
    d_mfs = membership_curb(np.array([curb_val]))
    v_mfs = membership_speed(np.array([speed_val]))

    d_crit, d_caut, d_safe = d_mfs["critical"][0], d_mfs["caution"][0], d_mfs["safe"][0]
    v_low, v_mod, v_high = v_mfs["low"][0], v_mfs["moderate"][0], v_mfs["high"][0]

    # Step 2: Evaluate Mamdani rule base (min = AND, max = OR)
    # R1: Critical curb -> Override | R2: Caution & High speed -> Override
    r_override = max(d_crit, min(d_caut, v_high))
    # R3: Caution & Moderate | R4: Caution & Low | R5: Safe & High -> Blend
    r_blend = max(min(d_caut, v_mod), min(d_caut, v_low), min(d_safe, v_high))
    # R6: Safe & Moderate | R7: Safe & Low -> Full Trust in DAVE-2 CNN
    r_full = max(min(d_safe, v_mod), min(d_safe, v_low))

    # Step 3: Implication (clipping) & aggregation across all output membership functions
    agg = np.fmax(
        np.fmin(r_override, w_mfs["override"]),
        np.fmax(np.fmin(r_blend, w_mfs["blend"]), np.fmin(r_full, w_mfs["full_trust"])),
    )
    if np.sum(agg) < 1e-9:
        return 0.5
    # Step 4: Centroid defuzzification to continuous CNN authority weight w_CNN
    return float(fuzz.defuzz(w_univ, agg, "centroid"))


def generate_plots(out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    d_univ = np.linspace(0.0, 2.0, 201)
    v_univ = np.linspace(0.0, 15.0, 151)
    w_univ = np.linspace(0.0, 1.0, 101)

    d_mfs = membership_curb(d_univ)
    v_mfs = membership_speed(v_univ)
    w_mfs = membership_authority(w_univ)

    d_grid = np.linspace(0.05, 1.95, 45)
    v_grid = np.linspace(0.5, 14.5, 45)
    surface = np.zeros((len(v_grid), len(d_grid)))
    for i, v in enumerate(v_grid):
        for j, d in enumerate(d_grid):
            surface[i, j] = mamdani_authority(float(d), float(v), w_univ, w_mfs)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    ax = axes[0, 0]
    for label, color in [("critical", "#d62728"), ("caution", "#ff7f0e"), ("safe", "#2ca02c")]:
        ax.plot(d_univ, d_mfs[label], label=label.capitalize(), color=color, linewidth=2.2)
    ax.set_title("Fuzzy Input 1: Lateral Curb Distance (m)", fontweight="bold")
    ax.set_xlabel("Distance to Road Curb (m)")
    ax.set_ylabel("Membership Degree")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[0, 1]
    for label, color in [("low", "#1f77b4"), ("moderate", "#9467bd"), ("high", "#d62728")]:
        ax.plot(v_univ, v_mfs[label], label=label.capitalize(), color=color, linewidth=2.2)
    ax.set_title("Fuzzy Input 2: Vehicle Forward Speed (m/s)", fontweight="bold")
    ax.set_xlabel("Vehicle Speed (m/s)")
    ax.set_ylabel("Membership Degree")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1, 0]
    for label, color in [("override", "#d62728"), ("blend", "#ff7f0e"), ("full_trust", "#2ca02c")]:
        ax.plot(w_univ, w_mfs[label], label=label.replace("_", " ").title(), color=color, linewidth=2.2)
    ax.set_title("Fuzzy Output: CNN Authority Weight w_CNN", fontweight="bold")
    ax.set_xlabel("Weight w_CNN (0 = Fuzzy Override, 1 = Full CNN)")
    ax.set_ylabel("Membership Degree")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1, 1]
    im = ax.imshow(
        surface,
        extent=[d_grid[0], d_grid[-1], v_grid[0], v_grid[-1]],
        origin="lower",
        aspect="auto",
        cmap="RdYlGn",
        vmin=0.0,
        vmax=1.0,
    )
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("CNN Authority Weight (w_CNN)")
    ax.set_title("Mamdani Neuro-Fuzzy Supervisory Arbitration Surface", fontweight="bold")
    ax.set_xlabel("Lateral Curb Distance (m)")
    ax.set_ylabel("Vehicle Speed (m/s)")

    fig.tight_layout()
    out_path = out_dir / "hybrid_neuro_fuzzy_system.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved hybrid neuro-fuzzy figure to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    default_out = str(Path(__file__).resolve().parent / "assignment2_kitti_outputs")
    parser.add_argument("--out-dir", default=default_out)
    args = parser.parse_args()
    generate_plots(Path(args.out_dir))


if __name__ == "__main__":
    main()
