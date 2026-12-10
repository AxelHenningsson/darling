"""The mean profile of a pixel along each scanned motor, to measure the resolution function.

Run this on scans that are already analysed with rocking.py, mosa.py, strain.py or
strain_mosa.py: it reads the <name>.dar5 and <name>_maps.h5 files that these wrote. On a
perfect crystal the curve that one pixel measures over a scan is the resolution function of
the microscope, while the curve summed over the detector is wider (the peak sits at a different
place in each pixel). Here the peak of each pixel is shifted to a common centre before the
pixels are averaged. Two mean profiles are made:

    measured   the measured curves of the pixels, each normalised and shifted by the fitted
               centre of its peak. The shifts are a fraction of a motor step, so the mean
               profile is sampled finer than the motor step.
    fitted     the mean of the Gaussians that were fitted to the pixels, each centred on zero

Which scan gives which width:

    rolling (samRz)   a 1D scan of the rolling motor (rocking.py), or a mosa scan (mosa.py)
    rocking, 2theta   a theta-2theta scan (strain.py with FIT = True). A 1D rocking scan
                      only cuts through the resolution function at one 2theta, which is
                      narrower than the full rocking width when the function is tilted in
                      the plane of the rocking angle and 2theta. Both widths are given.

For each scan it writes to OUT_DIR:

    <name>_resolution.png   the mean profiles
    <name>_resolution.h5    the mean profiles and the widths
    <name>_resolution.txt   the widths
"""

import glob
import json
import os

import h5py
import numpy as np

import pipeline

# =============================================================================================
# Parameters
# =============================================================================================

# the analysed scans, as the <name>_maps.h5 files that the analysis scripts wrote (the
# <name>.dar5 files are read from the same folder). A pattern takes all the files it matches.
RESULTS = [
    "/home/s20a/cretton_dec26_analysis/analysis/rocking/*_maps.h5",
    "/home/s20a/cretton_dec26_analysis/analysis/strain/*_maps.h5",
]

# folder to write the results to. None writes next to each maps file.
OUT_DIR = None

# where the centre and the width of the peak in each pixel are taken from:
#   "fit"   the Gaussian fit (the scan must be analysed with FIT = True)
#   "com"   the centre of mass and the covariance of the intensity
#   "auto"  "fit" when the fit was made, else "com" (3D scans have no fit)
CENTRE = "auto"

# weight of each pixel in the mean: "equal", or "intensity" for its summed intensity
WEIGHTING = "equal"

# only the pixels with a clean peak are used. The quality of a pixel is how well a Gaussian
# with its fitted centre and width describes its measured curve (R squared: 1 is a perfect
# Gaussian, noisy curves and curves with several peaks are lower). The <name>_resolution.png
# shows which pixels were used. 0 uses all the pixels with a fit.
MIN_FIT_QUALITY = 0.9

# pixels with a width (fwhm) that is far from the median width of the pixels are left out,
# e.g a single hot readout that is fitted as a very narrow peak. The limit is in units of the
# spread of the widths (scaled median absolute deviation of the log of the width). None
# switches this off.
WIDTH_OUTLIERS = 4.0

# pixels with a summed intensity below this are left out
MIN_INTENSITY = 0.0

# region of the saved maps to use, (row_min, row_max, column_min, column_max). None uses all.
ROI = None

# the profiles reach this many (median) full widths at half maximum from the centre
PROFILE_RANGE = 3.0

# number of points of the measured mean profile per motor step
OVERSAMPLING = 4

# The widths of a theta-2theta scan are also given in reciprocal space, relative to |q|. The
# Bragg angle and the motors are taken from the parameters that strain.py was run with. Set
# the scattering angle here (degrees) to use another value, None uses the one from strain.py.
TWO_THETA = None

# =============================================================================================

files = sorted(path for pattern in RESULTS for path in glob.glob(pattern))
if not files:
    raise FileNotFoundError(f"No maps files match {RESULTS}")

for maps_file in files:
    name = os.path.basename(maps_file)[: -len("_maps.h5")]
    out_dir = OUT_DIR or os.path.dirname(maps_file)
    os.makedirs(out_dir, exist_ok=True)
    pipeline.log(f"=== {name} ===")

    result = pipeline.load_result(maps_file, ROI)
    labels = result["labels"]
    ndim = len(labels)

    # the centre and the covariance of the peak in each pixel
    centres, covariances, ok, source = pipeline.pixel_gaussians(
        result, CENTRE, MIN_INTENSITY
    )
    quality = pipeline.fit_quality(result, centres, covariances, ok)
    with_peak = ok.sum()
    ok &= np.nan_to_num(quality) >= MIN_FIT_QUALITY
    pipeline.log(
        f"{ok.sum()} of the {with_peak} pixels with a peak have a fit quality above "
        f"{MIN_FIT_QUALITY} (median quality {np.nanmedian(quality):.3f})"
    )
    if WIDTH_OUTLIERS is not None and ok.any():
        ok &= pipeline.typical_widths(covariances, ok, WIDTH_OUTLIERS)
        pipeline.log(f"{ok.sum()} of these have a width close to the median width")
    if ok.sum() < 10:
        pipeline.log(
            "too few pixels to use, skipping this scan. Lower MIN_FIT_QUALITY?"
        )
        continue
    pipeline.log(
        f"using {ok.sum()} pixels, centres and widths of the pixels from: {source}"
    )
    weights = result["intensity"][ok] if WEIGHTING == "intensity" else np.ones(ok.sum())
    sigmas = np.sqrt(np.einsum("...ii->...i", covariances[ok]))
    pixel_fwhm = pipeline.FWHM * np.percentile(sigmas, [16, 50, 84], axis=0)

    # the measured mean profile
    half_ranges = PROFILE_RANGE * pixel_fwhm[1]
    profiles = pipeline.mean_profiles(
        result, centres, ok, half_ranges, WEIGHTING, OVERSAMPLING
    )

    lines = [f"{name}: widths (fwhm) in units of the motors, from {ok.sum()} pixels"]
    widths = {}
    curves = []
    for axis, label in enumerate(labels):
        x = profiles["offsets"][axis]
        projection = profiles["projection"][axis]
        fitted = pipeline.fitted_profile(x, sigmas[:, axis], weights)
        fwhm_gaussian, gaussian = pipeline.fit_profile(x, projection)
        w = {
            "pixels_median": float(pixel_fwhm[1, axis]),
            "pixels_16_percent": float(pixel_fwhm[0, axis]),
            "pixels_84_percent": float(pixel_fwhm[2, axis]),
            "mean_of_fits": pipeline.half_maximum_width(x, fitted),
            "measured_profile": pipeline.half_maximum_width(x, projection),
            "measured_profile_gaussian": fwhm_gaussian,
            "motor_step": profiles["steps"][axis],
        }
        curves.append({f"mean of the pixel fits ({source})": fitted})
        curves[-1]["Gaussian fit of the measured profile"] = gaussian / np.nanmax(
            projection
        )
        lines += [
            f"  {label} (step {w['motor_step']:.3g})",
            f"    median over the pixels            {w['pixels_median']:.4g}"
            f"   (16 % to 84 %: {w['pixels_16_percent']:.4g} to {w['pixels_84_percent']:.4g})",
            f"    mean of the pixel fits            {w['mean_of_fits']:.4g}",
            f"    measured mean profile             {w['measured_profile']:.4g}",
            f"    Gaussian fit of the mean profile  {w['measured_profile_gaussian']:.4g}",
        ]
        if "cut" in profiles:
            w["measured_cut"] = pipeline.half_maximum_width(x, profiles["cut"][axis])
            lines.append(
                f"    measured cut through the centre   {w['measured_cut']:.4g}"
            )
        widths[label] = w

    ellipses = {}
    if ndim == 2:
        # the tilt of the resolution function in the plane of the two motors
        pixels = np.average(covariances[ok], axis=0, weights=weights)
        measured = pipeline.fit_joint_profile(profiles["offsets"], profiles["joint"])
        ellipses = {"2D Gaussian fit of the mean profile": measured}
        ellipses[f"mean of the pixel fits ({source})"] = pixels
        for title, covariance in [
            ("mean of the pixel fits", pixels),
            ("2D Gaussian fit of the measured mean profile", measured),
        ]:
            w = pipeline.covariance_widths(covariance)
            widths[title] = w
            lines += [
                f"  {labels[0]} against {labels[1]}, {title}",
                f"    summed over the other motor   {labels[0]} {w['projection'][0]:.4g}"
                f"   {labels[1]} {w['projection'][1]:.4g}",
                f"    cut through the centre        {labels[0]} {w['cut'][0]:.4g}"
                f"   {labels[1]} {w['cut'][1]:.4g}",
                f"    long and short axis           {w['principal'][0]:.4g}"
                f"   {w['principal'][1]:.4g}",
                f"    slope of the long axis        {w['slope']:.4g} {labels[0]} per {labels[1]}"
                f"   (correlation {w['rho']:.3f})",
            ]

            # reciprocal space, for a scan that was analysed as a strain scan
            settings = result["settings"]
            two_theta = TWO_THETA or result["two_theta"]
            if two_theta is None or "STRAIN_MOTOR" not in settings:
                continue
            strain_axis = [
                i for i, l in enumerate(labels) if l != settings["ROCKING_MOTOR"]
            ][0]
            reciprocal = pipeline.reciprocal_covariance(
                covariance,
                1 - strain_axis,
                strain_axis,
                two_theta,
                settings["ROCKING_PER_TWO_THETA"],
                settings["STRAIN_MOTOR_SCALE"],
            )
            q = pipeline.covariance_widths(reciprocal)
            widths[title + ", reciprocal space"] = q
            lines += [
                f"    in reciprocal space, relative to |q| (2theta = {two_theta:.4f} degrees)",
                f"      across q (rocking)          {q['projection'][0]:.4g}"
                f"   cut {q['cut'][0]:.4g}",
                f"      along q (strain)            {q['projection'][1]:.4g}"
                f"   cut {q['cut'][1]:.4g}",
                f"      correlation                 {q['rho']:.3f}",
            ]

    for line in lines:
        pipeline.log(line)

    # save the widths (.txt), the profiles (.h5) and a figure (.png)
    base = os.path.join(out_dir, name + "_resolution")
    with open(base + ".txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    with h5py.File(base + ".h5", "w") as f:
        for axis, label in enumerate(labels):
            f[f"{label}/offset"] = profiles["offsets"][axis]
            f[f"{label}/measured"] = profiles["projection"][axis]
            for curve_name, curve in zip(
                ["mean_of_fits", "gaussian_fit"], curves[axis].values()
            ):
                f[f"{label}/{curve_name}"] = curve
            if "cut" in profiles:
                f[f"{label}/measured_cut"] = profiles["cut"][axis]
        if "joint" in profiles:
            f["measured_2d"] = profiles["joint"]
        f["pixels_used"] = ok
        f["fit_quality"] = quality
        f.attrs["motor_names"] = json.dumps(labels)
        f.attrs["widths"] = json.dumps(widths)
        f.attrs["settings"] = json.dumps(
            {k: v for k, v in globals().items() if k.isupper()}
        )
    pipeline.log(f"saved {base}.txt and {base}.h5")
    pipeline.resolution_figure(
        result,
        profiles,
        quality,
        ok,
        curves,
        ellipses,
        base + ".png",
        suptitle=f"{name}: mean profile of {ok.sum()} pixels",
    )
