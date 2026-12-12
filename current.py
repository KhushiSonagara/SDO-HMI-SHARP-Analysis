import numpy as np

def computeJz(bx, by, bx_err, by_err, conf_disambig, bitmap):

    ny, nx = bx.shape

    derx = np.zeros((ny, nx))
    dery = np.zeros((ny, nx))

    err_term1 = np.zeros((ny, nx))
    err_term2 = np.zeros((ny, nx))

    jz = np.zeros((ny, nx))
    jz_err = np.zeros((ny, nx))

    # ---------- d(By)/dx ----------
    for i in range(1, nx-1):
        for j in range(ny):
            derx[j, i] = (by[j, i+1] - by[j, i-1]) * 0.5
            err_term1[j, i] = (
                by_err[j, i+1]**2 +
                by_err[j, i-1]**2
            )

    # ---------- d(Bx)/dy ----------
    for i in range(nx):
        for j in range(1, ny-1):
            dery[j, i] = (bx[j+1, i] - bx[j-1, i]) * 0.5
            err_term2[j, i] = (
                bx_err[j+1, i]**2 +
                bx_err[j-1, i]**2
            )

    # ---------- Left edge ----------
    i = 0
    for j in range(ny):
        derx[j, i] = (
            -3*by[j, i]
            +4*by[j, i+1]
            -by[j, i+2]
        ) * 0.5

    # ---------- Right edge ----------
    i = nx-1
    for j in range(ny):
        derx[j, i] = (
            3*by[j, i]
            -4*by[j, i-1]
            +by[j, i-2]
        ) * 0.5

    # ---------- Bottom ----------
    j = 0
    for i in range(nx):
        dery[j, i] = (
            -3*bx[j, i]
            +4*bx[j+1, i]
            -bx[j+2, i]
        ) * 0.5

    # ---------- Top ----------
    j = ny-1
    for i in range(nx):
        dery[j, i] = (
            3*bx[j, i]
            -4*bx[j-1, i]
            +bx[j-2, i]
        ) * 0.5

    for j in range(1, ny-1):
        for i in range(1, nx-1):

            jz[j, i] = derx[j, i] - dery[j, i]

            jz_err[j, i] = (
                0.5 *
                np.sqrt(
                    err_term1[j, i] +
                    err_term2[j, i]
                )
            )

    return jz, jz_err, derx, dery

import numpy as np

def compute_conversion_factor(
    RSUN_REF,
    RSUN_OBS,
    DSUN_OBS,
    CDELT1
):

    MU0 = 4 * np.pi * 1e-7

    radsindeg = np.pi / 180.0

    cdelt1_arcsec = (
        np.arctan(
            (RSUN_REF * CDELT1 * radsindeg)
            / DSUN_OBS
        )
        / radsindeg
    ) * 3600.0

    conversion = (
        (1 / cdelt1_arcsec)
        * (RSUN_OBS / RSUN_REF)
        * 0.00010
        * (1 / MU0)
        * 1000.0
    )

    return conversion

def calculate_current_parameters(obs, pixel_area):
    """
    Computes MEANJZD and TOTUSJZ.
    """

    MU0 = 4 * np.pi * 1e-7

    # Error maps
    Bp_err = obs.Bp_err
    Bt_err = obs.Bt_err

    # SHARP convention
    Bt_official = -obs.Bt

    jz, jz_err, derx, dery = computeJz(
        obs.Bp,
        Bt_official,
        Bp_err,
        Bt_err,
        obs.conf_disambig,
        obs.bitmap
    )

    obs.Jz = jz

    header = obs.headers["Br"]

    RSUN_REF = header["RSUN_REF"]
    RSUN_OBS = header["RSUN_OBS"]
    DSUN_OBS = header["DSUN_OBS"]
    CDELT1 = header["CDELT1"]

# ------------------------------------
# Conversion factor
# ------------------------------------

    conversion = compute_conversion_factor(
    RSUN_REF,
    RSUN_OBS,
    DSUN_OBS,
    CDELT1
    )

# ------------------------------------
# Official SHARP mask
# ------------------------------------

    valid = (
    (obs.bitmap >= 30)
    &
    (obs.conf_disambig >= 70)
    &
    np.isfinite(jz)
    )

# ------------------------------------
# MEANJZD
# ------------------------------------

    MEANJZD = np.mean(
    jz[valid]
    ) * conversion

# ------------------------------------
# TOTUSJZ
# ------------------------------------

    Jz_physical = (
    np.abs(jz[valid])
    * conversion
    / 1000.0
    )

    TOTUSJZ = np.sum(
    Jz_physical
    * pixel_area
    )

    return {

    "MEANJZD": MEANJZD,

    "TOTUSJZ": TOTUSJZ

}