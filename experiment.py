import math
import numpy as np

def get_quartile(values: list[int], quartile_decimal: float) -> int | float:
    values.sort()
    position = (len(values) + 1) * quartile_decimal

    decimal = str(position).split(".")[1]

    if decimal == "0":
        return values[int(position) - 1]

    else:
        lower_value = values[int(math.floor(position)) - 1]
        decimal_part =  "0." + str(position).split(".")[1]
        decimal_part = float(decimal_part)
        next_value = values[int(math.floor(position))]

        return lower_value + decimal_part * (next_value - lower_value)

def get_standard_deviation(values: list[int], sample: bool = True) -> float | int:
    mean = sum(values) / len(values)
    deviation = [value - mean for value in values]
    squared_deviation = [value ** 2 for value in deviation]

    if sample:
        n = len(values) - 1

    else:
        n = len(values)

    variance = sum(squared_deviation) / n
    return math.sqrt(variance)

def calculate_bmi(height: np.array, weight: np.array) -> np.array:
    bmi = weight / height ** 2
    return bmi

np_height = np.array([1.73, 1.68, 1.71, 1.89, 1.79])
np_weight = np.array([65.4, 59.2, 63.6, 88.4, 68.7])
result = calculate_bmi(np_height, np_weight)