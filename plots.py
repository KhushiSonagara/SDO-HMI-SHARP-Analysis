import matplotlib.pyplot as plt


def plot_magnetic_fields(obs):
    """
    Plot Br, Bt and Bp side by side.
    """

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 6)
    )

    # -------------------------
    # Br
    # -------------------------
    im1 = axes[0].imshow(
        obs.Br,
        origin="lower",
        cmap="gray"
    )

    axes[0].set_title("Br (Radial)")
    axes[0].set_xlabel("X")
    axes[0].set_ylabel("Y")

    plt.colorbar(
        im1,
        ax=axes[0],
        shrink=0.8,
        label="Gauss"
    )

    # -------------------------
    # Bt
    # -------------------------
    im2 = axes[1].imshow(
        obs.Bt,
        origin="lower",
        cmap="gray"
    )

    axes[1].set_title("Bt (Theta)")
    axes[1].set_xlabel("X")
    axes[1].set_ylabel("Y")

    plt.colorbar(
        im2,
        ax=axes[1],
        shrink=0.8,
        label="Gauss"
    )

    # -------------------------
    # Bp
    # -------------------------
    im3 = axes[2].imshow(
        obs.Bp,
        origin="lower",
        cmap="gray"
    )

    axes[2].set_title("Bp (Phi)")
    axes[2].set_xlabel("X")
    axes[2].set_ylabel("Y")

    plt.colorbar(
        im3,
        ax=axes[2],
        shrink=0.8,
        label="Gauss"
    )

    plt.tight_layout()

    return fig
import matplotlib.pyplot as plt
import numpy as np


def plot_neutral_line(obs, neutral):

    fig, ax = plt.subplots(figsize=(8, 6))

    vmax = np.nanpercentile(np.abs(obs.Br), 99)

    im = ax.imshow(
        obs.Br,
        origin="lower",
        cmap="gray",
        vmin=-vmax,
        vmax=vmax
    )

    ax.contour(
        neutral["STRONG_PIL"],
        levels=[0.5],
        colors="red",
        linewidths=2
    )

    ax.set_title("Strong-field Neutral Line")

    plt.colorbar(
        im,
        ax=ax,
        label="Br (Gauss)"
    )

    return fig
def plot_pil_mask(neutral):

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.imshow(
        neutral["PIL_MASK"],
        cmap="gray",
        origin="lower"
    )

    ax.set_title("Polarity Inversion Line")

    return fig
def plot_strong_pil(neutral):

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.imshow(
        neutral["STRONG_PIL"],
        cmap="hot",
        origin="lower"
    )

    ax.set_title("Strong-field Neutral Line (>150 G)")

    return fig
def plot_bpt(neutral):

    fig, ax = plt.subplots(figsize=(8, 6))

    im = ax.imshow(
        neutral["BPT"],
        origin="lower",
        cmap="viridis"
    )

    plt.colorbar(
        im,
        ax=ax,
        label="Gauss"
    )

    ax.set_title("Potential Transverse Field")

    return fig