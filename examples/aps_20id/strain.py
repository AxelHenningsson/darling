"""Batch analysis of 2D theta-2theta strain scans collected at APS 20-ID.

The sample is rocked (samRx) at each step of obrx, the scattering angle 2theta of the objective.

Set the parameters below and run the script. For each scan it writes to OUT_DIR:

    <sample>_<scan>.dar5      background subtracted data, load with darling.DataSet(path)
    <sample>_<scan>_maps.h5   intensity, centre of mass, fwhm, peaks and relative strain maps,
                              with and without the coupling and gradient correction
    <sample>_<scan>.png       overview figure
    <sample>_<scan>_scan.png  intensity over the scanned motors

The relative strain is computed from the centre of mass of the 2theta motor as

    strain = -(delta 2theta / 2) / tan(theta)

where delta 2theta is the shift from the centre of the scanned 2theta range.
"""

import os

import pipeline

# =============================================================================================
# Parameters
# =============================================================================================

# folder that holds the scan files. Each step of 2theta is its own h5 file, named
# <dataset>_tth00, <dataset>_tth01, ... with a dark file before and after it. If these are
# written to one folder each, give a pattern that matches all of the folders:
# DATA_DIR = "/home/s20a/cretton_dec26/gh2/SAMPLE_tth*"
DATA_DIR = "/home/s20a/cretton_dec26/gh2/SAMPLE"

# the scans to process, one after the other. A scan is given by the names of its files,
# "SAMPLE_tth*" takes the rocking scans of all the 2theta steps (dark files are skipped) and "all"
# takes all the scan files in DATA_DIR. A range of file numbers, "600-680", or a list of
# file numbers, "600,603,606", also works.
SCAN_IDS = ["SAMPLE_tth*"]

# folder to write the results to
OUT_DIR = "/home/s20a/cretton_dec26_analysis/analysis/strain"

# the scanned motor(s) in the order of the motor dimensions, e.g ["samRx", "obrx"].
# None finds them from the data.
MOTORS = None

# number of frames collected at each motor position, these are summed. Either repeat the scan
# and give all the repeats in SCAN_IDS (e.g "522-526"), or take several frames per position
# within a file. None finds the number from the motor positions.
FRAMES_PER_POSITION = None

# the scanned motor that measures the scattering angle, obrx is the 2theta of the objective.
# With "auto" this is the scanned motor that is not a motor of the sample stage.
STRAIN_MOTOR = "obrx"

# degrees of 2theta per unit of the strain motor. At 20-ID obrx is negative for a positive
# scattering angle (2theta = -obrx), so that a larger obrx is a smaller 2theta: -1.
STRAIN_MOTOR_SCALE = -1.0

# the material and the reflection, these give the Bragg angle theta that converts the shift in
# 2theta to strain. Unit cell as [a, b, c, alpha, beta, gamma] in Angstrom and degrees.
UNIT_CELL = [2.8665, 2.8665, 2.8665, 90.0, 90.0, 90.0]  # bcc iron
HKL = (1, 1, 0)

# x-ray energy in keV. None uses the energy stored in the scan file.
ENERGY = None

# The centre of mass of the strain motor (2theta) is corrected before the strain is computed:
#
# gradient (a linear ramp) over the detector.
#   True            fit the gradient over the pixels that hold signal and remove it
#   False           leave it in
#   (1e-6, -2e-6)   remove this gradient (units of the strain motor per pixel, along the rows
#                   and along the columns), e.g the values fitted on a reference scan
# NOTE: a fitted gradient also removes a real strain gradient over the field of view. With
# ALIGN_STEPS on, the false gradient from the moving image is already gone: on grain 707 a
# fitted gradient then put a ramp of about 1e-4 back in, from the rim of the grain.
CORRECT_GRADIENT = False

# the 2theta that is taken as zero strain: "centre" for the centre of the scanned 2theta
# range, "median" for the median over the sample, or a position of the 2theta motor.
STRAIN_REFERENCE = "centre"

# The centre of mass of the rocking angle (theta) holds both the lattice rotation and the
# strain. From Braggs law a strain moves theta by half of what it moves 2theta, this part is
# removed to leave the lattice rotation.
ROCKING_MOTOR = "samRx"

# shift of the rocking motor per degree of shift in 2theta under strain. 0.5 from Braggs law,
# -0.5 when the rocking motor turns against the scattering angle, as samRx does at 20-ID. The
# log prints the slope that is measured between the two maps as a check. 0 switches the
# correction off.
ROCKING_PER_TWO_THETA = -0.5

# When the objective moves to a new 2theta the image of the sample moves along the rows of the
# detector. A pixel then sees a different part of the sample at each 2theta, which shows as a
# false strain gradient along the rows (about 6e-4 over grain 707). The frames of each step
# are moved back by the shift of its image:
#   (-4650, 0)   a fixed shift (rows, columns) in pixels per degree of 2theta. The shift is a
#                property of the instrument: -4650 rows per degree was measured on the
#                structure inside grain 707 (gh2 frames of 2048 x 1500 pixels), with it the
#                strain inside the grain has no gradient along the rows left.
#   "line"       register the image of each step to the brightest step, fit a straight line
#                through the shifts and move the steps by the line. The log prints the slope.
#   True         register each step and move it by its own shift
#   False        leave the frames as they are
# The steps are registered on the structure inside the sample and not on its outline, which is
# blurred and moves less (-3800 rows per degree on grain 707). "line" and True also remove a
# real strain gradient along the rows. The log prints the shifts.
ALIGN_STEPS = (-4650, 0)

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

# fit a 2D Gaussian to each pixel, see mosa.py for how long this takes
FIT = False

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
    strain_axis = pipeline.strain_axis(dset, STRAIN_MOTOR)
    step_shifts = None
    if ALIGN_STEPS is not False:
        step_shifts = pipeline.align_steps(dset, strain_axis, ALIGN_STEPS)
    maps = pipeline.analyse(dset, K, FIT, MIN_INTENSITY, MIN_REGION)
    maps["background_mean"] = background_mean
    maps["background_sigma"] = background_sigma
    maps["step_shifts"] = step_shifts
    mask = maps["mask"]

    panels = [
        dict(
            image=maps["intensity"],
            title="summed intensity",
            cmap="magma",
            label="counts",
        )
    ]
    for axis in range(2):
        panel = dict(
            image=pipeline.masked(maps["com"][..., axis], mask),
            title=f"centre of mass {pipeline.motor_label(dset, axis)}",
            cmap="viridis",
        )
        if axis == strain_axis:
            # red and blue around the centre of the scanned 2theta range
            panel.update(
                cmap="RdBu_r", symmetric=True, centre=pipeline.scan_centre(dset, axis)
            )
        panels.append(panel)

    # the scattering angle of the reflection from the material and the energy
    two_theta = pipeline.bragg_two_theta(dset, UNIT_CELL, HKL, ENERGY)

    # remove the gradient over the detector from the centre of mass of the strain motor
    corrected, correction = pipeline.correct_two_theta(
        maps["com"], strain_axis, [], mask, coupling=False, gradient=CORRECT_GRADIENT
    )
    maps["com_strain_motor_corrected"] = corrected
    pipeline.log(f"gradient per row and per column: {correction['gradient']}")

    # strain from the shift in 2theta: delta 2theta = -2 * strain * tan(theta)
    reference = pipeline.strain_reference(dset, strain_axis, STRAIN_REFERENCE)
    pipeline.log(f"zero strain at {STRAIN_MOTOR} = {reference} ({STRAIN_REFERENCE})")
    shift = pipeline.delta_two_theta(corrected, mask, STRAIN_MOTOR_SCALE, reference)
    uncorrected_shift = pipeline.delta_two_theta(
        maps["com"][..., strain_axis], mask, STRAIN_MOTOR_SCALE, reference
    )
    maps["delta_two_theta"] = shift
    maps["relative_strain"] = pipeline.relative_strain(shift, two_theta)
    maps["relative_strain_uncorrected"] = pipeline.relative_strain(
        uncorrected_shift, two_theta
    )

    # the lattice rotation: the rocking angle without the part that the strain moves it by
    rocking_axis = pipeline.motor_axis(dset, ROCKING_MOTOR)
    com_rocking = maps["com"][..., rocking_axis]
    slope = pipeline.measured_slope(com_rocking, shift, mask)
    pipeline.log(
        f"measured slope of {ROCKING_MOTOR} against 2theta: {slope:.3f} "
        f"(0.5 or -0.5 for pure strain, used for the correction: {ROCKING_PER_TWO_THETA})"
    )
    maps["lattice_rotation"] = pipeline.strain_free_rocking_angle(
        com_rocking, shift, mask, ROCKING_PER_TWO_THETA
    )
    maps["strain_correction_parameters"] = dict(
        two_theta=two_theta,
        gradient=correction["gradient"],
        rocking_per_two_theta=ROCKING_PER_TWO_THETA,
        measured_slope=slope,
    )

    panels += [
        dict(
            image=pipeline.masked(maps["lattice_rotation"], mask),
            title=f"lattice rotation ({ROCKING_MOTOR} without strain)",
            cmap="viridis",
            label="degrees",
        ),
        dict(
            image=maps["relative_strain"],
            title="relative strain",
            cmap="RdBu_r",
            symmetric=True,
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
