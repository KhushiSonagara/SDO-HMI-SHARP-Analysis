import numpy as np


# ==========================================================
# GREEN'S FUNCTION POTENTIAL FIELD
# ==========================================================

def greenpot(bz):
    """
    Compute the horizontal potential field using the
    Green's function method from the official SHARP code.
    """

    ny, nx = bz.shape

    dz = 0.001

    pfpot = np.zeros((ny, nx))
    rdist = np.zeros((ny, nx))
    bztmp = np.nan_to_num(bz, nan=0.0)

    bpx = np.zeros((ny, nx))
    bpy = np.zeros((ny, nx))

    # -------------------------------------------------------
    # Distance lookup table
    # -------------------------------------------------------

    for y in range(ny):
        for x in range(nx):
            r = x * x + y * y + dz * dz
            rdist[y, x] = 1.0 / np.sqrt(r)

    iwindow = 10

    print("Computing potential field...")

    for y in range(ny):

        for x in range(nx):

            if np.isnan(bz[y, x]):
                continue

            total = 0.0

            ys = max(0, y - iwindow)
            ye = min(ny, y + iwindow)

            xs = max(0, x - iwindow)
            xe = min(nx, x + iwindow)

            for yy in range(ys, ye):

                for xx in range(xs, xe):

                    total += (
                        bztmp[yy, xx]
                        * rdist[abs(yy - y), abs(xx - x)]
                        * dz
                    )

            pfpot[y, x] = total

    # -------------------------------------------------------
    # Horizontal components
    # -------------------------------------------------------

    for y in range(1, ny - 1):

        for x in range(1, nx - 1):

            bpx[y, x] = -0.5 * (
                pfpot[y, x + 1]
                - pfpot[y, x - 1]
            )

            bpy[y, x] = -0.5 * (
                pfpot[y + 1, x]
                - pfpot[y - 1, x]
            )

    return bpx, bpy


# ==========================================================
# FREE MAGNETIC ENERGY
# ==========================================================

def calculate_free_energy(obs, pixel_area):
    """
    Compute

        MEANPOT
        TOTPOT
        RHO_TOT

    following the official SHARP implementation.
    """

    header = obs.headers["Br"]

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

    # -------------------------------------------------------
    # SHARP convention
    # -------------------------------------------------------

    bx = obs.Bp
    by = -obs.Bt

    bx_err = obs.Bp_err
    by_err = obs.Bt_err

    # -------------------------------------------------------
    # Potential field
    # -------------------------------------------------------

    bpx, bpy = greenpot(obs.Br)

    # -------------------------------------------------------
    # Valid pixels
    # -------------------------------------------------------

    mask = (
        (obs.bitmap >= 30)
        &
        (obs.conf_disambig >= 70)
        &
        np.isfinite(bx)
        &
        np.isfinite(by)
        &
        np.isfinite(bpx)
        &
        np.isfinite(bpy)
    )

    count = np.count_nonzero(mask)

    if count == 0:

        return {

            "MEANPOT": np.nan,
            "MEANPOT_ERR": np.nan,

            "TOTPOT": np.nan,
            "TOTPOT_ERR": np.nan,

            "RHO_TOT": np.nan,
            "RHO_MAP": np.full_like(bx, np.nan),
        }

    # -------------------------------------------------------
    # Difference field
    # -------------------------------------------------------

    diff2 = (
        (bx - bpx) ** 2
        +
        (by - bpy) ** 2
    )

    # -------------------------------------------------------
    # Pal et al. (2018)
    # Free magnetic energy density
    # -------------------------------------------------------

    rho_map = diff2 / (8.0 * np.pi)

    rho_tot = np.sum(
        rho_map[mask]
    ) * pixel_area

    # -------------------------------------------------------
    # Official SHARP parameters
    # -------------------------------------------------------

    factor = (
        cdelt1_arcsec
        * cdelt1_arcsec
        * (RSUN_REF / RSUN_OBS)
        * (RSUN_REF / RSUN_OBS)
        * 100.0
        * 100.0
    )

    meanpot = (
        np.sum(diff2[mask])
        /
        (count * 8.0 * np.pi)
    )

    totpot = (
        np.sum(diff2[mask] * factor)
        /
        (8.0 * np.pi)
    )

    # -------------------------------------------------------
    # Error propagation
    # -------------------------------------------------------

    err = np.sum(

        4.0
        * (bx[mask] - bpx[mask]) ** 2
        * (bx_err[mask] ** 2)

        +

        4.0
        * (by[mask] - bpy[mask]) ** 2
        * (by_err[mask] ** 2)

    )

    meanpot_err = (
        np.sqrt(err)
        /
        (count * 8.0 * np.pi)
    )

    totpot_err = (
        np.sqrt(err)
        * abs(factor)
        /
        (8.0 * np.pi)
    )

    print("MEANPOT :", meanpot)
    print("TOTPOT  :", totpot)
    print("RHO_TOT :", rho_tot)

    return {

        "MEANPOT": meanpot,
        "MEANPOT_ERR": meanpot_err,

        "TOTPOT": totpot,
        "TOTPOT_ERR": totpot_err,

        "RHO_TOT": rho_tot,
        "RHO_MAP": rho_map,
    }
# ==========================================================
# MAGNETIC SHEAR PARAMETERS
# ==========================================================

def calculate_shear_parameters(obs):
    """
    Compute

        MEANSHR
        SHRGT45

    following the official SHARP implementation.
    """

    # -------------------------------------------------------
    # Observed magnetic field (SHARP convention)
    # -------------------------------------------------------

    bx = obs.Bp
    by = -obs.Bt
    bz = obs.Br

    bx_err = obs.Bp_err
    by_err = obs.Bt_err
    bz_err = obs.Br_err

    # -------------------------------------------------------
    # Potential field
    # -------------------------------------------------------

    bpx, bpy = greenpot(obs.Br)

    # -------------------------------------------------------
    # Valid pixels
    # -------------------------------------------------------

    mask = (
        (obs.bitmap >= 30)
        &
        (obs.conf_disambig >= 70)
        &
        np.isfinite(bx)
        &
        np.isfinite(by)
        &
        np.isfinite(bz)
        &
        np.isfinite(bpx)
        &
        np.isfinite(bpy)
        &
        np.isfinite(bx_err)
        &
        np.isfinite(by_err)
        &
        np.isfinite(bz_err)
    )

    count = np.count_nonzero(mask)

    if count == 0:

        return {
            "MEANSHR": np.nan,
            "MEANSHR_ERR": np.nan,
            "SHRGT45": np.nan,
        }

    # -------------------------------------------------------
    # Shear angle
    # -------------------------------------------------------

    dot = (
        bx * bpx
        +
        by * bpy
        +
        bz * bz
    )

    mag_obs = np.sqrt(
        bx**2 +
        by**2 +
        bz**2
    )

    mag_pot = np.sqrt(
        bpx**2 +
        bpy**2 +
        bz**2
    )

    cosine = dot / (mag_obs * mag_pot)

    cosine = np.clip(cosine, -1.0, 1.0)

    shear = np.degrees(
        np.arccos(cosine)
    )

    meanshr = np.mean(
        shear[mask]
    )

    shrgt45 = (
        np.count_nonzero(
            shear[mask] > 45.0
        )
        / count
    ) * 100.0

    # -------------------------------------------------------
    # Error estimation
    # -------------------------------------------------------

    term1 = (
        bx * by * bpy
        - by**2 * bpx
        + bz * bx * bz
        - bz**2 * bpx
    )

    part1 = (
        bx**2 +
        by**2 +
        bz**2
    )

    part2 = (
        bpx**2 +
        bpy**2 +
        bz**2
    )

    part3 = (
        bx * bpx
        +
        by * bpy
        +
        bz**2
    )

    denominator = (
        part1**3
        * part2
        * (
            1.0
            - (part3**2) / (part1 * part2)
        )
    )

    valid = (
        mask
        &
        (denominator != 0)
    )

    err = np.sum(
        (
            term1[valid] ** 2
            *
            bx_err[valid] ** 2
            *
            3.0
        )
        /
        denominator[valid]
    )

    meanshr_err = (
        np.sqrt(err)
        /
        np.count_nonzero(valid)
    ) * (180.0 / np.pi)

    print("MEANSHR :", meanshr)
    print("SHRGT45 :", shrgt45)

    return {

        "MEANSHR": meanshr,
        "MEANSHR_ERR": meanshr_err,
        "SHRGT45": shrgt45,
    }