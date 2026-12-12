import streamlit as st
import jsoc_service
import pandas as pd
import numpy as np
from downloader import download_observation
from loader import load_observation
from sharp.utils import compute_derived_fields
from sharp.magnetic import calculate_magnetic_parameters
from sharp.current import calculate_current_parameters
from sharp.plots import plot_magnetic_fields
from validation import (
    validate_magnetic,
    validate_current
)
from sharp.helicity import calculate_helicity_parameters
from sharp.potential import (
    calculate_free_energy,
    calculate_shear_parameters,
)
from sharp.neutral_line import calculate_strong_field_neutral_line
from sharp.plots import (
    plot_neutral_line,
    plot_pil_mask,
    plot_strong_pil,
    plot_bpt,
)


st.set_page_config(
    page_title="Solar Active Region Explorer",
    page_icon="☀️",
    layout="wide"
)


def get_active_regions(df):

    # No observations returned
    if df.empty:

        return pd.DataFrame(
            columns=[
                "HARPNUM",
                "NOAA_ARS"
            ]
        )

    # HARPNUM is required
    if "HARPNUM" not in df.columns:

        raise KeyError(
            "JSOC returned data, but HARPNUM is missing.\n"
            f"Available columns: {df.columns.tolist()}"
        )

    # NOAA_ARS is optional
    if "NOAA_ARS" not in df.columns:

        df["NOAA_ARS"] = "No NOAA Number"

    regions = (
        df[
            [
                "HARPNUM",
                "NOAA_ARS"
            ]
        ]
        .drop_duplicates(
            subset=["HARPNUM"]
        )
        .reset_index(drop=True)
    )

    regions["NOAA_ARS"] = (
        regions["NOAA_ARS"]
        .fillna("No NOAA Number")
    )

    return regions

st.title("☀️ Solar Active Region Explorer")

st.write(
    "Select a date to search for all active regions observed by SDO/HMI."
)

selected_date = st.date_input("Observation Date")


# =====================================================
# SEARCH BUTTON
# =====================================================

if st.button("🔍 Find Active Regions"):

    try:

        with st.spinner("Searching JSOC..."):

            result = jsoc_service.search_observations(
                str(selected_date)
            )

            df = result["jsoc"].to_pandas()

            regions = get_active_regions(df)

            st.session_state["regions"] = regions
            st.session_state["df"] = df

        st.success("Search Complete!")

    except Exception as e:
        st.exception(e)


# =====================================================
# DISPLAY RESULTS
# =====================================================

if "regions" in st.session_state:

    regions = st.session_state["regions"]
    df = st.session_state["df"]

    if regions.empty:
        st.warning("No Active Regions Found.")
        st.stop()

    regions["label"] = (
        "HARPNUM "
        + regions["HARPNUM"].astype(str)
        + " | NOAA "
        + regions["NOAA_ARS"].astype(str)
    )

    selected_label = st.selectbox(
        "🌞 Choose Active Region",
        regions["label"]
    )

    selected_region = regions[
        regions["label"] == selected_label
    ].iloc[0]

    harpnum = selected_region["HARPNUM"]

    observations = (
        df[df["HARPNUM"] == harpnum]
        .sort_values("T_REC")
        .reset_index(drop=True)
    )

    selected_time = st.selectbox(
        "🕒 Choose Observation Time",
        observations["T_REC"]
    )

    observation = observations[
        observations["T_REC"] == selected_time
    ].iloc[0]

    st.subheader("Selected Observation")

    st.write(f"**HARPNUM:** {observation['HARPNUM']}")
    st.write(f"**NOAA Region:** {observation['NOAA_ARS']}")
    st.write(f"**Observation Time:** {observation['T_REC']}")

    # =====================================================
# ANALYZE BUTTON
# =====================================================

    if st.button("🚀 Analyze Active Region"):

        # -----------------------------
        # Download observation
        # -----------------------------
        with st.spinner("Downloading SHARP observation..."):

            folder = download_observation(
                observation["HARPNUM"],
                observation["T_REC"]
            )

        # -----------------------------
        # Load observation
        # -----------------------------
        with st.spinner("Loading observation..."):

            obs = load_observation(
                folder,
                observation["HARPNUM"]
            )

        # -----------------------------
        # Compute derived quantities
        # -----------------------------
        obs = compute_derived_fields(obs)

        import numpy as np

        header = obs.headers["Br"]

        MU0 = 4 * np.pi * 1e-7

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
        )             * 3600.0


        # Physical pixel size on the Sun (meters)
        pixel_size = (
        CDELT1
        * np.pi / 180.0
        * RSUN_REF
        )

        pixel_area = pixel_size ** 2

        # -----------------------------
        # Compute magnetic parameters
        # -----------------------------
        magnetic = calculate_magnetic_parameters(
            obs,
            pixel_area
        )

        # -----------------------------
        # compute current parameters
        # -----------------------------
        current = calculate_current_parameters(
            obs,
            pixel_area
        )

        # -----------------------------
        # Compute helicity parameters
        # -----------------------------

        helicity = calculate_helicity_parameters(
           obs
        )

        energy = calculate_free_energy(
           obs,
           pixel_area
        )
        
        shear = calculate_shear_parameters(
           obs
        )
        neutral_line = calculate_strong_field_neutral_line(
           obs
        )
        official_helicity = {

    "MEANJZH": observation["MEANJZH"],

    "TOTUSJH": observation["TOTUSJH"],

    "ABSNJZH": observation["ABSNJZH"],

    "MEANALP": observation["MEANALP"],

    "SAVNCPP": observation["SAVNCPP"],

}
        official_energy = {

    "MEANPOT": observation["MEANPOT"],

    "TOTPOT": observation["TOTPOT"],

}
        official_shear = {

    "MEANSHR": observation["MEANSHR"],

    "SHRGT45": observation["SHRGT45"],

}
        print("Returned helicity =", helicity)


        magnetic_validation = validate_magnetic(
            magnetic,
            observation
        )

        current_validation = validate_current(
            current,
            observation
        )

        # -----------------------------
        # Save everything
        # -----------------------------
        st.session_state["folder"] = folder
        st.session_state["obs"] = obs
        st.session_state["magnetic"] = magnetic
        st.session_state["current"] = current
        st.session_state["magnetic_validation"] = magnetic_validation
        st.session_state["current_validation"] = current_validation
        st.session_state["helicity"] = helicity
        st.session_state["official_helicity"] = official_helicity
        st.session_state["energy"] = energy
        st.session_state["official_energy"] = official_energy
        st.session_state["shear"] = shear
        st.session_state["official_shear"] = official_shear
        st.session_state["neutral_line"] = neutral_line
# =====================================================
# DISPLAY LOADED OBSERVATION
# =====================================================

if "obs" in st.session_state:

    obs = st.session_state["obs"]

    st.success("✅ Download Complete!")
    st.success("✅ Observation Loaded!")

    # ------------------------------------
    # Derived Quantities
    # ------------------------------------
    st.subheader("Derived Quantities")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Mean Bh",
            f"{obs.Bh.mean():.2f} G"
        )

    with col2:
        st.metric(
            "Mean |B|",
            f"{obs.B.mean():.2f} G"
        )

    with col3:
        st.metric(
            "Mean γ",
            f"{obs.gamma.mean():.2f}°"
        )

    # ------------------------------------
    # Magnetic Field Images
    # ------------------------------------
    st.divider()

    st.subheader("🧲 Magnetic Field Components")

    fig = plot_magnetic_fields(obs)

    st.pyplot(fig)


# =====================================================
# MAGNETIC PARAMETERS
# =====================================================

if "magnetic" in st.session_state:

    magnetic = st.session_state["magnetic"]

    st.divider()

    st.subheader("🧲 Magnetic Parameters")

    c1, c2 = st.columns(2)

    with c1:

        st.metric(
            "USFLUX",
            f"{magnetic['USFLUX']:.3e} Mx"
        )

        st.metric(
            "MEANGAM",
            f"{magnetic['MEANGAM']:.2f}°"
        )

        st.metric(
            "MEANGBH",
            f"{magnetic['MEANGBH']:.2f}"
        )

    with c2:

        st.metric(
            "MEANGBT",
            f"{magnetic['MEANGBT']:.2f}"
        )

        st.metric(
            "MEANGBZ",
            f"{magnetic['MEANGBZ']:.2f}"
        )


# =====================================================
# CURRENT PARAMETERS
# =====================================================

if "current" in st.session_state:

    current = st.session_state["current"]

    st.divider()

    st.subheader("⚡ Current Density")

    c1, c2 = st.columns(2)

    with c1:

        st.metric(
            "MEANJZD",
            f"{current['MEANJZD']:.5f} mA/m²"
        )

    with c2:

        st.metric(
            "TOTUSJZ",
            f"{current['TOTUSJZ']:.3e} A"
        )

# =====================================================
# HELICITY PARAMETERS
# =====================================================

if "helicity" in st.session_state:

    helicity = st.session_state["helicity"]

    st.divider()

    st.subheader("🌀 Current Helicity")

    c1, c2, c3, c4, c5 = st.columns(5)

    with c1:

        st.metric(
            "MEANJZH",
            f"{helicity['MEANJZH']:.5f}"
        )

    with c2:

        st.metric(
            "TOTUSJH",
            f"{helicity['TOTUSJH']:.3e}"
        )

    with c3:

        st.metric(
            "ABSNJZH",
            f"{helicity['ABSNJZH']:.3e}"
        )

    with c4:

        st.metric(
        "MEANALP",
        f"{helicity['MEANALP']:.3f} Mm⁻¹"
    )
    with c5:
       st.metric(
        "SAVNCPP",
        f"{helicity['SAVNCPP']:.3e}"
    )
# =====================================================
# FREE MAGNETIC ENERGY
# =====================================================

if "energy" in st.session_state:

    energy = st.session_state["energy"]

    st.divider()

    st.subheader("🔥 Free Magnetic Energy")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "MEANPOT",
            f"{energy['MEANPOT']:.3f}"
        )

    with c2:
        st.metric(
            "TOTPOT",
            f"{energy['TOTPOT']:.3e}"
        )

    with c3:
        st.metric(
            "RHO_TOT",
            f"{energy['RHO_TOT']:.3e}"
        )
# =====================================================
# PAL ET AL. DERIVED PARAMETERS
# =====================================================

if "energy" in st.session_state:

    energy = st.session_state["energy"]

    st.divider()

    st.subheader("📚 Derived Parameters")

    st.info(
        "These quantities are derived from the methodology "
        "of Pal et al. (2018) and are not official SHARP keywords."
    )

    st.metric(
        "RHO_TOT",
        f"{energy['RHO_TOT']:.3e}"
    )

    import matplotlib.pyplot as plt

    st.subheader("🔥 Free Magnetic Energy Density Map")

    fig, ax = plt.subplots(figsize=(7, 6))

    im = ax.imshow(
        energy["RHO_MAP"],
        origin="lower",
        cmap="inferno"
    )

    ax.set_title("Free Magnetic Energy Density")

    plt.colorbar(
        im,
        ax=ax,
        label="ρe"
    )

    st.pyplot(fig)
# =====================================================
# MAGNETIC SHEAR
# =====================================================

if "shear" in st.session_state:

    shear = st.session_state["shear"]

    st.divider()

    st.subheader("📐 Magnetic Shear")

    c1, c2 = st.columns(2)

    with c1:

        st.metric(
            "MEANSHR",
            f"{shear['MEANSHR']:.2f}°"
        )

    with c2:

        st.metric(
            "SHRGT45",
            f"{shear['SHRGT45']:.2f}%"
        )
# =====================================================
# VALIDATION
# =====================================================

if "magnetic_validation" in st.session_state:

    st.divider()

    st.subheader("✅ Magnetic Parameter Validation")

    st.dataframe(
        st.session_state["magnetic_validation"],
        use_container_width=True
    )


if "current_validation" in st.session_state:

    st.divider()

    st.subheader("✅ Current Parameter Validation")

    st.dataframe(
        st.session_state["current_validation"],
        use_container_width=True
    )

    # =====================================================
# HELICITY VALIDATION
# =====================================================

if (
    "helicity" in st.session_state
    and
    "official_helicity" in st.session_state
):

    helicity = st.session_state["helicity"]
    official = st.session_state["official_helicity"]

    st.divider()
    st.subheader("✅ Helicity Validation")

    rows = []

    parameters = [
        "MEANJZH",
        "TOTUSJH",
        "ABSNJZH",
        "MEANALP",
        "SAVNCPP",
    ]

    for key in parameters:

        calculated = helicity[key]
        official_value = float(official[key])

        if official_value != 0:
            error = (
                abs(calculated - official_value)
                / abs(official_value)
            ) * 100
        else:
            error = np.nan

        rows.append({
            "Parameter": key,
            "Calculated": calculated,
            "Official": official_value,
            "Relative Error (%)": error
        })

    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True
    )
# =====================================================
# FREE ENERGY VALIDATION
# =====================================================

if (
    "energy" in st.session_state
    and
    "official_energy" in st.session_state
):

    energy = st.session_state["energy"]
    official = st.session_state["official_energy"]

    st.divider()
    st.subheader("✅ Free Energy Validation")

    rows = []

    for key in ["MEANPOT", "TOTPOT"]:

        calculated = energy[key]
        official_value = float(official[key])

        if official_value != 0:
            error = (
                abs(calculated - official_value)
                / abs(official_value)
            ) * 100
        else:
            error = np.nan

        rows.append({
            "Parameter": key,
            "Calculated": calculated,
            "Official": official_value,
            "Relative Error (%)": error
        })

    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True
    )
# =====================================================
# SHEAR VALIDATION
# =====================================================

if (
    "shear" in st.session_state
    and
    "official_shear" in st.session_state
):

    shear = st.session_state["shear"]
    official = st.session_state["official_shear"]

    st.divider()

    st.subheader("✅ Shear Validation")

    rows = []

    for key in ["MEANSHR", "SHRGT45"]:

        calculated = shear[key]

        official_value = float(official[key])

        if official_value != 0:

            error = (
                abs(calculated - official_value)
                / abs(official_value)
            ) * 100

        else:

            error = np.nan

        rows.append({

            "Parameter": key,

            "Calculated": calculated,

            "Official": official_value,

            "Relative Error (%)": error

        })

    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True
    )
if "neutral_line" in st.session_state:

    neutral = st.session_state["neutral_line"]
    obs = st.session_state["obs"]

    st.subheader("➖ Strong-field Neutral Line")

    st.metric(
        "LNL",
        f"{neutral['LNL']/1e6:.2f} Mm"
    )

    st.pyplot(plot_pil_mask(neutral))

    st.pyplot(plot_strong_pil(neutral))

    st.pyplot(plot_neutral_line(obs, neutral))

    st.pyplot(plot_bpt(neutral))