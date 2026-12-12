from sunpy.net import Fido
from sunpy.net import attrs as a
import pandas as pd

from config import EMAIL, SERIES


def search_observations(date):

    start_time = f"{date}T00:00:00"
    end_time = f"{date}T23:59:59"

    result = Fido.search(
        a.Time(start_time, end_time),
        a.jsoc.Series(SERIES),
        a.jsoc.Notify(EMAIL)
    )

    return result


def result_to_dataframe(result):

    # -----------------------------------------
    # Check whether JSOC returned any results
    # -----------------------------------------

    if "jsoc" not in result:

        return pd.DataFrame()

    jsoc_result = result["jsoc"]

    if len(jsoc_result) == 0:

        return pd.DataFrame()

    df = jsoc_result.to_pandas()

    return df