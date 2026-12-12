import os
import shutil

from sunpy.net import Fido
from sunpy.net import attrs as a

from config import EMAIL, SERIES


def download_observation(harpnum, t_rec):
    """
    Downloads all SHARP FITS files for one observation.

    Parameters
    ----------
    harpnum : int
        HARP number

    t_rec : str
        Observation time (e.g. 2017.07.12_00:00:00_TAI)

    Returns
    -------
    str
        Folder containing downloaded FITS files.
    """

    # Clean previous download
    if os.path.exists("SHARP_DATA"):
        shutil.rmtree("SHARP_DATA")

    output_folder = "SHARP_DATA/Obs_01"
    os.makedirs(output_folder, exist_ok=True)

    # Search exact observation
    result = Fido.search(
        a.Time(t_rec, t_rec),
        a.jsoc.Series(SERIES),
        a.jsoc.PrimeKey("HARPNUM", int(harpnum)),
        a.jsoc.Notify(EMAIL)
    )

    # Download
    Fido.fetch(
        result,
        path=f"{output_folder}/{{file}}",
        overwrite=True
    )

    return output_folder