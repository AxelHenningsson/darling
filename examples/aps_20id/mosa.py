"""Batch analysis of 2D mosaicity scans (samRx and samRz) collected at APS 20-ID.

Set the parameters below and run the script. For each scan it writes to OUT_DIR:

    <sample>_<scan>.dar5      background subtracted data, load with darling.DataSet(path)
    <sample>_<scan>_maps.h5   intensity, centre of mass, fwhm, peaks, Gaussian fit and
                              rgb mosaicity maps
    <sample>_<scan>.png       overview figure
    <sample>_<scan>_scan.png  intensity over the scanned motors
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
SCAN_IDS = ["530-560"]

# folder to write the results to
OUT_DIR = "/home/s20a/cretton_dec26_analysis/analysis/mosa"

# the scanned motor(s) in the order of the motor dimensions, e.g ["samRx", "samRz"].
# None finds them from the data.
MOTORS = None

# number of frames collected at each motor position, these are summed. Either repeat the scan
# and give all the repeats in SCAN_IDS (e.g "522-526"), or take several frames per position
# within a file. None finds the number from the motor positions.
FRAMES_PER_POSITION = None

# detector region to load, (row_min, row_max, column_min, column_max). None loads all of it.
ROI = None

# how to remove the background:
#   "scan"      level and noise of each pixel from its own values over the scan: far more
#               frames than the dark files hold, and it includes what the beam adds. Each
#               pixel must diffract in less than about a third of the frames
#   "dark"      mean of the dark frames in the dark_before / dark_after files of the scan
#   "estimate"  estimate the noise from the scan itself (needs sparse diffraction signal)
#   "auto"      "dark" when dark files exist, else "estimate"
#   "none"      leave the data as it is (e.g the photon counting lambda detector)
BACKGROUND = "scan"

# remove the offset of each detector row in each frame before the noise is thresholded. The
# rows of the gh2 camera shift up and down together from frame to frame, which is a large part
# of the noise of a weak signal. The offset is the median of the row, so the signal must fill
# less than half of the width of the detector (or of the ROI) for this.
STRIPES = False

# average this many detector rows (the direction along the beam) before the noise is
# thresholded. The line beam smears a point of the sample over about ten rows of the gh2
# camera, so 8 rows costs no resolution and lowers the noise by about a factor 1.7. 0 for none.
SMOOTH_ROWS = 8

# readouts with a signal to noise ratio below these are set to zero, (primary, secondary).
# see darling.filters.snr_threshold
SNR = (5.0, 3.0)

# number of peaks to keep for each pixel
K = 3

# fit a 2D Gaussian to each pixel. The time this takes grows quickly with the number of scan
# points: about 2 minutes for the full gh2 detector on a 13 x 11 scan, but about 2 hours on
# a 62 x 43 scan (10 cores). Use a ROI for large scans.
FIT = True

# pixels with a summed intensity below this are left out of the maps and the fit
MIN_INTENSITY = 0.0

# pixels with signal that hang together in a region of fewer pixels than this are left out of
# the maps and the fit, e.g single pixels of noise away from the grain. 0 keeps all.
MIN_REGION = 0

# replace results that already exist
OVERWRITE = False

# =============================================================================================

PARAMETERS = {name: value for name, value in globals().items() if name.isupper()}

for scan_id in SCAN_IDS:
    name = pipeline.output_name(DATA_DIR, scan_id)
    pipeline.log(f"=== {name} ===")
    pipeline.check_output(OUT_DIR, name, OVERWRITE)

    # load, clean and analyse
    dset = pipeline.load(DATA_DIR, scan_id, MOTORS, ROI, 2, FRAMES_PER_POSITION)
    background_mean, background_sigma = pipeline.remove_background(
        dset, BACKGROUND, SNR, ROI, STRIPES, SMOOTH_ROWS
    )
    maps = pipeline.analyse(dset, K, FIT, MIN_INTENSITY, MIN_REGION)
    maps["background_mean"] = background_mean
    maps["background_sigma"] = background_sigma
    mask = maps["mask"]

    # the rgb mosaicity map from the centre of mass of the two motors
    rgb, colorkey, colorgrid = pipeline.mosa_rgb(maps["com"], mask)
    maps["mosa_rgb"] = rgb
    maps["mosa_colorkey"] = colorkey
    maps["mosa_colorgrid"] = colorgrid

    motors = [pipeline.motor_label(dset, 0), pipeline.motor_label(dset, 1)]
    panels = [
        dict(
            image=maps["intensity"],
            title="summed intensity",
            cmap="magma",
            label="counts",
        ),
        dict(
            image=pipeline.masked(maps["com"][..., 0], mask),
            title=f"centre of mass {motors[0]}",
            cmap="viridis",
            label="degrees",
        ),
        dict(
            image=pipeline.masked(maps["com"][..., 1], mask),
            title=f"centre of mass {motors[1]}",
            cmap="viridis",
            label="degrees",
        ),
        dict(
            image=rgb, title=f"mosaicity ({motors[0]}, {motors[1]})", colorkey=colorkey
        ),
    ]

    maps["scan_intensity"] = pipeline.scan_intensity(dset, mask)

    # save the cleaned data (.dar5), the maps (.h5) and an overview figure (.png)
    pipeline.save(dset, maps, PARAMETERS, OUT_DIR, name, OVERWRITE)
    pipeline.figure(
        panels,
        os.path.join(OUT_DIR, name + ".png"),
        suptitle=f"{name}: {dset.scan_params['scan_command']}",
    )

    # the intensity over the scanned motors, summed over the pixels that hold signal
    maps_file = os.path.join(OUT_DIR, name + "_scan.png")
    pipeline.scan_figure(
        dset,
        maps["scan_intensity"],
        maps_file,
        suptitle=f"{name}: intensity over the scan",
    )
