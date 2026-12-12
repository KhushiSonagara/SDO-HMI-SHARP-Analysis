import numpy as np


# ==========================================================
# Finite Difference (Official SHARP Scheme)
# ==========================================================

def compute_derivative(field):
    """
    Computes first derivatives using the same finite-difference
    scheme used in the official SHARP implementation.

    Returns
    -------
    dfdx : derivative along x (columns)
    dfdy : derivative along y (rows)
    """

    dfdx = np.zeros_like(field, dtype=float)
    dfdy = np.zeros_like(field, dtype=float)

    # Interior points
    dfdx[:, 1:-1] = (field[:, 2:] - field[:, :-2]) / 2.0
    dfdy[1:-1, :] = (field[2:, :] - field[:-2, :]) / 2.0

    # Left edge
    dfdx[:, 0] = (
        -3 * field[:, 0]
        + 4 * field[:, 1]
        - field[:, 2]
    ) / 2.0

    # Right edge
    dfdx[:, -1] = (
        3 * field[:, -1]
        - 4 * field[:, -2]
        + field[:, -3]
    ) / 2.0

    # Top edge
    dfdy[0, :] = (
        -3 * field[0, :]
        + 4 * field[1, :]
        - field[2, :]
    ) / 2.0

    # Bottom edge
    dfdy[-1, :] = (
        3 * field[-1, :]
        - 4 * field[-2, :]
        + field[-3, :]
    ) / 2.0

    return dfdx, dfdy


# ==========================================================
# Magnetic Parameters
# ==========================================================

def calculate_magnetic_parameters(obs, pixel_area):

    header = obs.headers["Br"]

    RSUN_REF = header["RSUN_REF"]
    RSUN_OBS = header["RSUN_OBS"]
    DSUN_OBS = header["DSUN_OBS"]
    CDELT1 = header["CDELT1"]

    print("CDELT1 =", CDELT1)
    print("RSUN_REF =", RSUN_REF)
    print("RSUN_OBS =", RSUN_OBS)
    print("DSUN_OBS =", DSUN_OBS)
    

    # ------------------------------------------------------
    # Pixel scale (same as SHARP)
    # ------------------------------------------------------

    radsindeg = np.pi / 180.0

    cdelt1_arcsec = (
        np.arctan(
            (RSUN_REF * CDELT1 * radsindeg) / DSUN_OBS
        )
        / radsindeg
    ) * 3600.0

    print("cdelt1_arcsec =", cdelt1_arcsec) 

    gradient_conversion = (
        (1.0 / cdelt1_arcsec)
        * (RSUN_OBS / RSUN_REF)
        * 1e6
    )
    print("gradient_conversion =", gradient_conversion)

    area_factor = (
        (cdelt1_arcsec ** 2)
        * (RSUN_REF / RSUN_OBS) ** 2
        * 100.0
        * 100.0
    )


    # ------------------------------------------------------
    # Derived quantities
    # ------------------------------------------------------

    Bh = np.sqrt(obs.Bp ** 2 + obs.Bt ** 2)

    B = np.sqrt(
        obs.Br ** 2 +
        obs.Bp ** 2 +
        obs.Bt ** 2
    )

    # ------------------------------------------------------
    # USFLUX
    # ------------------------------------------------------

    flux_mask = (
    (obs.bitmap >= 30)
    &
    (obs.conf_disambig >= 70)
    &
    np.isfinite(obs.Br)
)

    USFLUX = np.sum(
        np.abs(obs.Br[flux_mask])
    ) * area_factor

    print("Flux pixels =", np.sum(flux_mask))
  
    # ------------------------------------------------------
    # MEANGAM
    # ------------------------------------------------------

    gamma_mask = (
        (obs.bitmap >= 30)
        &
        (obs.conf_disambig >= 70)
        &
        np.isfinite(obs.gamma)
        &
        np.isfinite(Bh)
        &
        (Bh >= 150)
    )

    MEANGAM = np.mean(
        obs.gamma[gamma_mask]
    )

        # ------------------------------------------------------
    # MEANGBH
    # ------------------------------------------------------

    dBh_dx, dBh_dy = compute_derivative(Bh)

    grad_Bh = np.sqrt(
        dBh_dx**2 +
        dBh_dy**2
    )

    bh_mask = (
        (obs.bitmap >= 30)
        &
        (obs.conf_disambig >= 70)
        &
        np.isfinite(grad_Bh)
    )

    MEANGBH = np.mean(grad_Bh[bh_mask])

    # ------------------------------------------------------
    # MEANGBT
    # ------------------------------------------------------

    dB_dx, dB_dy = compute_derivative(B)

    grad_B = np.sqrt(
        dB_dx**2 +
        dB_dy**2
    )

    bt_mask = (
        (obs.bitmap >= 30)
        &
        (obs.conf_disambig >= 70)
        &
        np.isfinite(grad_B)
    )

    MEANGBT = np.mean(grad_B[bt_mask])

    # ------------------------------------------------------
    # MEANGBZ
    # ------------------------------------------------------

    dBr_dx, dBr_dy = compute_derivative(obs.Br)

    grad_Br = np.sqrt(
        dBr_dx**2 +
        dBr_dy**2
    )

    

    bz_mask = (
        (obs.bitmap >= 30)
        &
        (obs.conf_disambig >= 70)
        &
        np.isfinite(grad_Br)
    )

    MEANGBZ = np.mean(grad_Br[bz_mask])

    print("Mean raw gradient =", np.mean(grad_Br[bz_mask]))

    # ------------------------------------------------------
    # Return SHARP magnetic parameters
    # ------------------------------------------------------

    return {

        "USFLUX": float(USFLUX),

        "MEANGAM": float(MEANGAM),

        "MEANGBH": float(MEANGBH),

        "MEANGBT": float(MEANGBT),

        "MEANGBZ": float(MEANGBZ)

    }

    print("USFLUX using pixel_area =",
      np.sum(np.abs(obs.Br[flux_mask])) * pixel_area * 1e4)

    print("USFLUX using area_factor =",
      np.sum(np.abs(obs.Br[flux_mask])) * area_factor)