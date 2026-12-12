import os

from astropy.io import fits


class SHARPObservation:

    def __init__(self, folder):

        self.folder = folder

        # Magnetic field
        self.Br = None
        self.Bt = None
        self.Bp = None
        self.magnetogram = None
        self.magnetogram_err = None

        # Quality maps
        self.bitmap = None
        self.conf_disambig = None

        # FITS headers
        self.headers = {}

        # Derived quantities
        self.Bh = None
        self.B = None
        self.gamma = None
        self.Jz = None
        

    def load_segment(self, segment, harpnum):

        target = f".{harpnum}."

        filename = None

        for file in sorted(os.listdir(self.folder)):

            if target in file and file.endswith(f"{segment}.fits"):

                filename = os.path.join(self.folder, file)
                break

        if filename is None:
            raise FileNotFoundError(
                f"{segment} not found for HARPNUM {harpnum}"
            )

        with fits.open(filename) as hdul:

            if len(hdul) > 1:
                data = hdul[1].data
                header = hdul[1].header
            else:
                data = hdul[0].data
                header = hdul[0].header

        setattr(self, segment, data)
        self.headers[segment] = header

    def load_all(self, harpnum):

        for segment in [
    "Br",
    "Bt",
    "Bp",

    "Br_err",
    "Bt_err",
    "Bp_err",

    "magnetogram",

    "bitmap",
    "conf_disambig",
]:

            self.load_segment(segment, harpnum)


def load_observation(folder, harpnum):

    obs = SHARPObservation(folder)

    obs.load_all(harpnum)

    return obs


def load_error_segment(folder, segment, harpnum):

    target = f".{harpnum}."

    for file in sorted(os.listdir(folder)):

        if target in file and file.endswith(f"{segment}.fits"):

            filename = os.path.join(folder, file)

            with fits.open(filename) as hdul:

                if len(hdul) > 1:
                    return hdul[1].data

                return hdul[0].data

    raise FileNotFoundError(segment)