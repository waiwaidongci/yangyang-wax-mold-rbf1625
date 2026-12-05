"""Build process-specific contrasts and evaluate Gaussian reference responses."""
import numpy as np


# Expected reading contrasts for the wax pattern test jig, in degrees Celsius.
NOMINAL = {
    "balanced": (0.0, 0.0, 0.0),
    "pocket_warm": (0.0, 7.0, 3.5),
    "lip_bias": (8.0, 0.0, 2.5),
}
FIELDS = ("lip_minus_base", "pocket_minus_base", "surface_mean_minus_reference")
TOLERANCE = np.array([3.0, 3.0, 2.0])


def contrasts(row):
    lip, base, pocket, reference = (row[key] for key in ("lip_c", "base_c", "pocket_c", "reference_c"))
    return (lip - base, pocket - base, (lip + base + pocket) / 3 - reference)


def transform(readings, centers, sigma):
    distance_squared = np.sum(((readings[:, None, :] - centers[None, :, :]) / TOLERANCE) ** 2, axis=2)
    return np.exp(-distance_squared / (2 * sigma ** 2))
