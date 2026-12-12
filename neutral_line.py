import numpy as np
from scipy.ndimage import binary_dilation

from sharp.potential import greenpot


def calculate_strong_field_neutral_line(obs):
    """
    Calculate the Strong-field Neutral Line Length (LNL).

    The method identifies the polarity inversion line (PIL)
    between positive and negative radial magnetic fields and
    retains the portions where the potential transverse field
    exceeds 150 G.

    Returns
    -------
    dict
        LNL        : Strong-field neutral line length in meters
        PIL_MASK   : Boolean mask of the polarity inversion line
        STRONG_PIL : Boolean mask of the strong-field neutral line
        BPT        : Potential transverse magnetic field
        PIXEL_SIZE : Physical pixel size in meters
    """

    # =====================================================
    # 1. RADIAL MAGNETIC FIELD
    # =====================================================

    br = np.asarray(obs.Br, dtype=float)

    # =====================================================
    # 2. GET HEADER INFORMATION
    # =====================================================

    header = obs.headers["Br"]

    RSUN_REF = float(header["RSUN_REF"])
    CDELT1 = float(header["CDELT1"])

    # =====================================================
    # 3. CALCULATE PHYSICAL PIXEL SIZE
    # =====================================================
    #
    # CDELT1 is in degrees.
    #
    # pixel_size = angular pixel size × solar radius
    #
    # Result is in meters.
    #
    # =====================================================

    pixel_size = (
        CDELT1
        * np.pi
        / 180.0
        * RSUN_REF
    )

    # Check that pixel size is valid
    if not np.isfinite(pixel_size) or pixel_size <= 0:

        raise ValueError(
            f"Invalid pixel size calculated from header: "
            f"{pixel_size}. "
            f"Check CDELT1 and RSUN_REF."
        )

    # =====================================================
    # 4. POTENTIAL FIELD
    # =====================================================

    print("Computing potential field for neutral line...")

    bpx, bpy = greenpot(br)

    # Convert to arrays
    bpx = np.asarray(bpx, dtype=float)
    bpy = np.asarray(bpy, dtype=float)

    # =====================================================
    # 5. POTENTIAL TRANSVERSE FIELD
    # =====================================================

    bpt = np.sqrt(
        bpx**2 +
        bpy**2
    )

    # =====================================================
    # 6. VALID PIXELS
    # =====================================================

    valid = (
        (obs.bitmap >= 30)
        &
        (obs.conf_disambig >= 70)
        &
        np.isfinite(br)
        &
        np.isfinite(bpx)
        &
        np.isfinite(bpy)
        &
        np.isfinite(bpt)
    )

    # =====================================================
    # 7. POSITIVE AND NEGATIVE POLARITIES
    # =====================================================

    positive = (
        (br > 0)
        &
        valid
    )

    negative = (
        (br < 0)
        &
        valid
    )

    # =====================================================
    # 8. DILATE POLARITIES
    # =====================================================

    positive_expand = binary_dilation(
        positive,
        structure=np.ones((3, 3))
    )

    negative_expand = binary_dilation(
        negative,
        structure=np.ones((3, 3))
    )

    # =====================================================
    # 9. POLARITY INVERSION LINE
    # =====================================================

    pil_mask = (
        positive_expand
        &
        negative_expand
        &
        valid
    )

    # =====================================================
    # 10. STRONG-FIELD NEUTRAL LINE
    # =====================================================
    #
    # Pal et al. threshold:
    #
    # BPT > 150 G
    #
    # =====================================================

    strong_pil = (
        pil_mask
        &
        (bpt > 150.0)
        &
        np.isfinite(bpt)
    )

    # =====================================================
    # 11. COUNT STRONG PIL PIXELS
    # =====================================================

    strong_pil_count = int(
        np.count_nonzero(strong_pil)
    )

    # =====================================================
    # 12. CALCULATE LNL
    # =====================================================

    lnl = (
        strong_pil_count
        *
        pixel_size
    )

    # =====================================================
    # 13. DEBUG INFORMATION
    # =====================================================

    print()
    print("========== NEUTRAL LINE DEBUG ==========")

    print(
        "Pixel size       =",
        pixel_size,
        "m"
    )

    print(
        "Pixel size       =",
        pixel_size / 1e6,
        "Mm"
    )

    print(
        "Valid pixels     =",
        np.count_nonzero(valid)
    )

    print(
        "Positive pixels  =",
        np.count_nonzero(positive)
    )

    print(
        "Negative pixels  =",
        np.count_nonzero(negative)
    )

    print(
        "PIL pixels       =",
        np.count_nonzero(pil_mask)
    )

    print(
        "Strong PIL       =",
        strong_pil_count
    )

    print(
        "BPT min          =",
        np.nanmin(bpt)
    )

    print(
        "BPT max          =",
        np.nanmax(bpt)
    )

    print(
        "LNL              =",
        lnl,
        "m"
    )

    print(
        "LNL              =",
        lnl / 1e6,
        "Mm"
    )

    print("========================================")
    print()

    # =====================================================
    # 14. RETURN
    # =====================================================

    return {

        "LNL": lnl,

        "PIL_MASK": pil_mask,

        "STRONG_PIL": strong_pil,

        "BPT": bpt,

        "PIXEL_SIZE": pixel_size,

    }