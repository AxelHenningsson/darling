"""Batch analysis of 3D strain-mosaicity scans collected at APS 20-ID.

A mosaicity scan (samRx and samRz) is repeated at each step of obrx, the
scattering angle 2theta of the objective.

Set the parameters below and run the script. For each scan it writes to OUT_DIR:

    <sample>_<scan>.dar5      background subtracted data, load with darling.DataSet(path)
    <sample>_<scan>_maps.h5   intensity, centre of mass, fwhm, peaks, rgb mosaicity and
                              relative strain maps
    <sample>_<scan>.png       overview figure

NOTE: a 3D scan on the full detector is large, set a ROI.
"""

import os

import pipeline

# =============================================================================================
# Parameters
# =============================================================================================

# folder that holds the scan files of one sample
DATA_DIR = "/home/s20a/cretton_dec26/gh2/SAMPLE"

# the scans to process, one after the other. A scan that is spread over
# several files is given as the range of its file numbers, "530-560" (dark files in the range
# are skipped), or as a list of file numbers, "530,533,536".
SCAN_IDS = ["700-900"]

# folder to write the results to
OUT_DIR = "/home/s20a/cretton_dec26/analysis/strain_mosa"

# the scanned motor(s) in the order of the motor dimensions, e.g ["samRx", "samRz", "obrx"].
# None finds them from the data.
MOTORS = None

# the scanned motor that measures the scattering angle, obrx is the 2theta of the objective.
# With "auto" this is the scanned motor that is not a motor of the sample stage.
STRAIN_MOTOR = "obrx"

# degrees of 2theta per unit of the strain motor
STRAIN_MOTOR_SCALE = 1.0

# nominal scattering angle 2theta of the reflection in degrees. With None the relative strain
# map is skipped and only the centre of mass maps are written.
TWO_THETA = None

# detector region to load, (row_min, row_max, column_min, column_max). None loads all of it.
ROI = None

# how to remove the background:
#   "dark"      mean of the dark frames in the dark_before / dark_after files of the scan
#   "estimate"  estimate the noise from the scan itself (needs sparse diffraction signal)
#   "auto"      "dark" when dark files exist, else "estimate"
#   "none"      leave the data as it is (e.g the photon counting lambda detector)
BACKGROUND = "auto"

# readouts with a signal to noise ratio below these are set to zero, (primary, secondary).
# see darling.filters.snr_threshold
SNR = (5.0, 3.0)

# number of peaks to keep for each pixel
K = 3

# there is no Gaussian fit for 3D scans
FIT = False

# pixels with a summed intensity below this are left out of the maps and the fit
MIN_INTENSITY = 0.0

# replace results that already exist
OVERWRITE = False

# =============================================================================================

PARAMETERS = {name: value for name, value in globals().items() if name.isupper()}

for scan_id in SCAN_IDS:
    name = pipeline.output_name(DATA_DIR, scan_id)
    pipeline.log(f"=== {name} ===")
    pipeline.check_output(OUT_DIR, name, OVERWRITE)

    # load, clean and analyse
    dset = pipeline.load(DATA_DIR, scan_id, MOTORS, ROI, ndim=3)
    background_mean, background_sigma = pipeline.remove_background(dset, BACKGROUND, SNR, ROI)
    maps = pipeline.analyse(dset, K, FIT, MIN_INTENSITY)
    maps["background_mean"] = background_mean
    maps["background_sigma"] = background_sigma
    mask = maps["mask"]

    strain_axis = pipeline.strain_axis(dset, STRAIN_MOTOR)
    mosa_axes = [axis for axis in range(3) if axis != strain_axis]

    # the rgb mosaicity map from the centre of mass of the two sample rotations
    rgb, colorkey, colorgrid = pipeline.mosa_rgb(maps["com"][..., mosa_axes], mask)
    maps["mosa_rgb"] = rgb
    maps["mosa_colorkey"] = colorkey
    maps["mosa_colorgrid"] = colorgrid

    motors = [pipeline.motor_label(dset, axis) for axis in mosa_axes]
    panels = [
        dict(image=maps["intensity"], title="summed intensity", cmap="magma", label="counts"),
        dict(image=rgb, title=f"mosaicity ({motors[0]}, {motors[1]})", colorkey=colorkey),
        dict(
            image=pipeline.masked(maps["com"][..., strain_axis], mask),
            title=f"centre of mass {pipeline.motor_label(dset, strain_axis)}",
            cmap="jet",
        ),
    ]

    # relative strain from the centre of mass of the 2theta motor
    if TWO_THETA is not None:
        maps["relative_strain"] = pipeline.relative_strain(
            maps["com"][..., strain_axis], mask, TWO_THETA, STRAIN_MOTOR_SCALE
        )
        panels.append(
            dict(image=maps["relative_strain"], title="relative strain", cmap="RdBu_r", symmetric=True)
        )
    else:
        pipeline.log("TWO_THETA is not set, skipping the relative strain map")

    # save the cleaned data (.dar5), the maps (.h5) and an overview figure (.png)
    pipeline.save(dset, maps, PARAMETERS, OUT_DIR, name, OVERWRITE)
    pipeline.figure(
        panels,
        os.path.join(OUT_DIR, name + ".png"),
        suptitle=f"{name}: {dset.scan_params['scan_command']}",
    )
