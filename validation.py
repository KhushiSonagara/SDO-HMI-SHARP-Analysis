import pandas as pd


def relative_error(calculated, official):

    if official == 0:
        return 0.0

    return abs(calculated - official) / abs(official) * 100.0


def validate_magnetic(magnetic, observation):

    rows = []

    parameters = [
        "USFLUX",
        "MEANGAM",
        "MEANGBH",
        "MEANGBT",
        "MEANGBZ"
    ]

    for parameter in parameters:

        calculated = magnetic[parameter]
        official = float(observation[parameter])

        rows.append({
            "Parameter": parameter,
            "Calculated": calculated,
            "Official": official,
            "Absolute Error": abs(calculated - official),
            "Relative Error (%)": relative_error(
                calculated,
                official
            )
        })

    return pd.DataFrame(rows)


def validate_current(current, observation):

    rows = []

    parameters = [
        "MEANJZD",
        "TOTUSJZ"
    ]

    for parameter in parameters:

        calculated = current[parameter]
        official = float(observation[parameter])

        rows.append({
            "Parameter": parameter,
            "Calculated": calculated,
            "Official": official,
            "Absolute Error": abs(calculated - official),
            "Relative Error (%)": relative_error(
                calculated,
                official
            )
        })

    return pd.DataFrame(rows)