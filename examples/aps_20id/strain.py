"""Batch analysis of 2D theta-2theta strain scans collected at APS 20-ID.

The sample is rocked (samRx) at each step of obrx, the scattering angle 2theta of the objective.

Set the parameters below and run the script. For each scan it writes to OUT_DIR:

    <sample>_<scan>.dar5      background subtracted data, load with darling.DataSet(path)
    <sample>_<scan>_maps.h5   intensity, centre of mass, fwhm, peaks and relative strain maps,
                              with and without the coupling and gradient correction
    <sample>_<scan>.png       overview figure

The relative strain is computed from the centre of mass of the 2theta motor as

    strain = -(delta 2theta / 2) / tan(theta)

where delta 2theta is the shift from the median over the sample.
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
SCAN_IDS = ["600-620"]

# folder to write the results to
OUT_DIR = "/home/s20a/cretton_dec26/analysis/strain"

# the scanned motor(s) in the order of the motor dimensions, e.g ["samRx", "obrx"].
# None finds them from the data.
MOTORS = None

# the scanned motor that measures the scattering angle, obrx is the 2theta of the objective.
# With "auto" this is the scanned motor that is not a motor of the sample stage.
STRAIN_MOTOR = "obrx"

# degrees of 2theta per unit of the strain motor
STRAIN_MOTOR_SCALE = 1.0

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
# NOTE: a fitted gradient also removes a real strain gradient over the field of view.
CORRECT_GRADIENT = True

# The centre of mass of the rocking angle (theta) holds both the lattice rotation and the
# strain. From Braggs law a strain moves theta by half of what it moves 2theta, this part is
# removed to leave the lattice rotation.
ROCKING_MOTOR = "samRx"

# shift of the rocking motor per degree of shift in 2theta under strain. 0.5 from Braggs law,
# -0.5 when the rocking motor and the strain motor turn in opposite directions. The log prints
# the slope that is measured between the two maps as a check. 0 switches the correction off.
ROCKING_PER_TWO_THETA = 0.5

# detector region to load, (row_min, row_max, column_min, column_max). None loads all of it.
ROI = None

# how to remove the background:
#   "dark"      mean of the dark frames in the folders <DATA_DIR>_darks_before / _darks_after
#   "estimate"  estimate the noise from the scan itself (needs sparse diffraction signal)
#   "auto"      "dark" when dark files exist, else "estimate"
#   "none"      leave the data as it is (e.g the photon counting lambda detector)
BACKGROUND = "auto"

# readouts with a signal to noise ratio below these are set to zero, (primary, secondary).
# see darling.filters.snr_threshold
SNR = (5.0, 3.0)

# number of peaks to keep for each pixel
K = 3

# fit a 2D Gaussian to each pixel, see mosa.py for how long this takes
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
    dset = pipeline.load(DATA_DIR, scan_id, MOTORS, ROI, ndim=2)
    background_mean, background_sigma = pipeline.remove_background(dset, BACKGROUND, SNR, ROI)
    maps = pipeline.analyse(dset, K, FIT, MIN_INTENSITY)
    maps["background_mean"] = background_mean
    maps["background_sigma"] = background_sigma
    mask = maps["mask"]

    strain_axis = pipeline.strain_axis(dset, STRAIN_MOTOR)

    panels = [
        dict(image=maps["intensity"], title="summed intensity", cmap="magma", label="counts")
    ]
    for axis in range(2):
        panels.append(
            dict(
                image=pipeline.masked(maps["com"][..., axis], mask),
                title=f"centre of mass {pipeline.motor_label(dset, axis)}",
                cmap="jet",
            )
        )

    # the scattering angle of the reflection from the material and the energy
    two_theta = pipeline.bragg_two_theta(dset, UNIT_CELL, HKL, ENERGY)

    # remove the gradient over the detector from the centre of mass of the strain motor
    corrected, correction = pipeline.correct_two_theta(
        maps["com"], strain_axis, [], mask, coupling=False, gradient=CORRECT_GRADIENT
    )
    maps["com_strain_motor_corrected"] = corrected
    pipeline.log(f"gradient per row and per column: {correction['gradient']}")

    # strain from the shift in 2theta: delta 2theta = -2 * strain * tan(theta)
    shift = pipeline.delta_two_theta(corrected, mask, STRAIN_MOTOR_SCALE)
    uncorrected_shift = pipeline.delta_two_theta(maps["com"][..., strain_axis], mask, STRAIN_MOTOR_SCALE)
    maps["delta_two_theta"] = shift
    maps["relative_strain"] = pipeline.relative_strain(shift, two_theta)
    maps["relative_strain_uncorrected"] = pipeline.relative_strain(uncorrected_shift, two_theta)

    # the lattice rotation: the rocking angle without the part that the strain moves it by
    rocking_axis = pipeline.motor_axis(dset, ROCKING_MOTOR)
    com_rocking = maps["com"][..., rocking_axis]
    slope = pipeline.measured_slope(com_rocking, shift, mask)
    pipeline.log(
        f"measured slope of {ROCKING_MOTOR} against 2theta: {slope:.3f} "
        f"(0.5 for pure strain, used for the correction: {ROCKING_PER_TWO_THETA})"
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
            cmap="jet",
            label="degrees",
        ),
        dict(image=maps["relative_strain"], title="relative strain", cmap="RdBu_r", symmetric=True),
    ]

    # save the cleaned data (.dar5), the maps (.h5) and an overview figure (.png)
    pipeline.save(dset, maps, PARAMETERS, OUT_DIR, name, OVERWRITE)
    pipeline.figure(
        panels,
        os.path.join(OUT_DIR, name + ".png"),
        suptitle=f"{name}: {dset.scan_params['scan_command']}",
    )
