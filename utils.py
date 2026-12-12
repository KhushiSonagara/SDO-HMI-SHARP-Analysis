import numpy as np


def compute_derived_fields(obs):
    """
    Compute derived magnetic field quantities.

    Adds:
        obs.Bh
        obs.B
        obs.gamma
    """

    # Horizontal magnetic field
    obs.Bh = np.sqrt(obs.Bt**2 + obs.Bp**2)

    # Total magnetic field
    obs.B = np.sqrt(
        obs.Br**2 +
        obs.Bt**2 +
        obs.Bp**2
    )

    # Inclination angle
    obs.gamma = np.degrees(
        np.arctan2(
            obs.Bh,
            np.abs(obs.Br)
        )
    )

    return obs