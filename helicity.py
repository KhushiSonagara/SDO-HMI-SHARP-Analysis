import numpy as np

from loader import load_error_segment
from sharp.current import computeJz


def calculate_helicity_parameters(obs):
    """
    Compute SHARP helicity parameters.

    Returns
    -------
    dict
        MEANJZH
        TOTUSJH
        ABSNJZH
    """

    # -------------------------------------------------
    # Header
    # -------------------------------------------------

    header = obs.headers["Br"]

    harpnum = header["HARPNUM"]

    RSUN_REF = header["RSUN_REF"]
    RSUN_OBS = header["RSUN_OBS"]
    DSUN_OBS = header["DSUN_OBS"]
    CDELT1 = header["CDELT1"]

    radsindeg = np.pi / 180.0

    cdelt1_arcsec = (
        np.arctan(
            (RSUN_REF * CDELT1 * radsindeg)
            / DSUN_OBS
        )
        / radsindeg
    ) * 3600.0

    # -------------------------------------------------
    # Error Maps
    # -------------------------------------------------

    Bp_err = load_error_segment(
        obs.folder,
        "Bp_err",
        harpnum
    )

    Bt_err = load_error_segment(
        obs.folder,
        "Bt_err",
        harpnum
    )

    Br_err = load_error_segment(
        obs.folder,
        "Br_err",
        harpnum
    )

    # -------------------------------------------------
    # SHARP convention
    # -------------------------------------------------

    Bt_official = -obs.Bt

    # -------------------------------------------------
    # Compute Jz
    # -------------------------------------------------

    jz, jz_err, _, _ = computeJz(
        obs.Bp,
        Bt_official,
        Bp_err,
        Bt_err,
        obs.conf_disambig,
        obs.bitmap
    )

    print("Raw Jz")
    print(
        np.nanmin(jz),
        np.nanmax(jz),
        np.nanmean(jz)
    )

    # -------------------------------------------------
    # Accumulate helicity
    # -------------------------------------------------

    sum_h = 0.0
    sum_abs = 0.0
    err = 0.0
    count = 0

    ny, nx = obs.Br.shape

    for y in range(ny):
        for x in range(nx):

            if obs.bitmap[y, x] < 30:
                continue

            if obs.conf_disambig[y, x] < 70:
                continue

            if not np.isfinite(obs.Br[y, x]):
                continue

            if not np.isfinite(jz[y, x]):
                continue

            if not np.isfinite(jz_err[y, x]):
                continue

            if not np.isfinite(Br_err[y, x]):
                continue

            if obs.Br[y, x] == 0:
                continue

            if jz[y, x] == 0:
                continue

            value = (
                jz[y, x]
                * obs.Br[y, x]
                * (1.0 / cdelt1_arcsec)
                * (RSUN_OBS / RSUN_REF)
            )

            sum_h += value
            sum_abs += abs(value)

            err += (
                (jz_err[y, x] ** 2)
                * (obs.Br[y, x] ** 2)
                +
                (Br_err[y, x] ** 2)
                * (jz[y, x] ** 2)
            )

            count += 1

    # -------------------------------------------------
    # Final Parameters
    # -------------------------------------------------

    print("Valid Pixels :", count)

    if count == 0:

        MEANJZH = np.nan
        TOTUSJH = np.nan
        ABSNJZH = np.nan

    else:

        MEANJZH = sum_h / count
        TOTUSJH = sum_abs
        ABSNJZH = abs(sum_h)

# -------------------------------------------------
# MEANALP
# -------------------------------------------------

    mask = (
    (obs.bitmap >= 30)
    & (obs.conf_disambig >= 70)
    & np.isfinite(jz)
    & np.isfinite(obs.Br)
    & np.isfinite(jz_err)
    & np.isfinite(Br_err)
    & (jz != 0)
    & (obs.Br != 0)
)

    A = np.sum(jz[mask] * obs.Br[mask])
    B = np.sum(obs.Br[mask] ** 2)

    C = (
    (1.0 / cdelt1_arcsec)
    * (RSUN_OBS / RSUN_REF)
    * 1e6
)

    MEANALP = (A / B) * C

    total = np.sum(
    (obs.Br[mask] ** 2) * (jz_err[mask] ** 2)
    + (
        jz[mask]
        - 2.0 * obs.Br[mask] * A / B
    ) ** 2
    * (Br_err[mask] ** 2)
)

    MEANALP_ERR = (C / B) * np.sqrt(total)
    print("MEANALP :", MEANALP)

# -------------------------------------------------
# SAVNCPP
# -------------------------------------------------

    mask = (
    (obs.bitmap >= 30)
    & (obs.conf_disambig >= 70)
    & np.isfinite(jz)
    & np.isfinite(obs.Br)
)

    C = (
    (1.0 / cdelt1_arcsec)
    * 0.00010
    * (1.0 / (4 * np.pi * 1e-7))
    * (RSUN_REF / RSUN_OBS)
)

    positive = mask & (obs.Br > 0)
    negative = mask & (obs.Br <= 0)

    sum_positive = np.sum(jz[positive]) * C
    sum_negative = np.sum(jz[negative]) * C

    SAVNCPP = abs(sum_positive) + abs(sum_negative)

    SAVNCPP_ERR = (
    np.sqrt(np.sum(jz_err[mask] ** 2))
    * abs(C)
)
    print("SAVNCPP :", SAVNCPP)
    print("Official:", header["SAVNCPP"])

    print("\nOfficial")
    print("MEANJZH :", header["MEANJZH"])
    print("TOTUSJH :", header["TOTUSJH"])
    print("ABSNJZH :", header["ABSNJZH"])
    print("MEANALP :", header["MEANALP"])
    print("SAVNCPP:", header["SAVNCPP"])
    return {
    "MEANJZH": MEANJZH,
    "TOTUSJH": TOTUSJH,
    "ABSNJZH": ABSNJZH,
    "MEANALP": MEANALP,
    "MEANALP_ERR": MEANALP_ERR,
    "SAVNCPP": SAVNCPP,
    "SAVNCPP_ERR": SAVNCPP_ERR,
}