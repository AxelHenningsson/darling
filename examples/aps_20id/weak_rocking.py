"""Rocking curve maps of a scan with a very weak signal (samRx, or samRz for a rolling scan).

rocking.py thresholds each readout against the noise of a single pixel, which leaves nothing
when the signal is a few counts on a few counts of noise. Here the frames are first cleaned
and smoothed as in frame_signal.py (dark, hot readouts, the offsets of the detector rows,
binning and a Gaussian), so that the maps have a lower resolution than the detector but a
noise that is low enough to see the signal. Then, for each pixel of the smoothed frames:

    background    the median of the pixel over the scan (the signal must be there in less
                  than half of the frames of the scan)
    noise         the scatter of the pixel over the scan
    signal        the readouts that are more than SNR times the noise above the background
                  and that hang together, over the detector and over neighbouring frames, in
                  a group of at least MIN_SIZE detector pixels. Noise gives small groups.

and from the signal the same maps as rocking.py: summed intensity, centre of mass and width
of the rocking curve of each pixel. The rocking curve of the whole grain (the frames summed
over the pixels with signal) is fitted with a Gaussian.

For each scan it writes to OUT_DIR:

    <sample>_<scan>_weak.png         the maps
    <sample>_<scan>_weak_curve.png   the rocking curve of the pixels with signal
    <sample>_<scan>_weak_frames.png  the frames around the peak, in units of the noise
    <sample>_<scan>_weak_maps.h5     the maps, the curve and the smoothed frames

Run frame_signal.py first when it is not clear that there is any signal at all.
"""

import json
import os

import h5py
import numpy as np

import pipeline

# =============================================================================================
# Parameters
# =============================================================================================

# folder that holds the scan files of one sample
DATA_DIR = "/home/s20a/cretton_dec26/gh2/aligning_grain_707"

# the scans to process, one after the other. A scan is the number of its file.
SCAN_IDS = ["2178"]

# folder to write the results to
OUT_DIR = "/home/s20a/cretton_dec26_analysis/analysis/weak_rocking"

# the scanned motor, e.g ["samRx"]. None finds it from the data.
MOTORS = None

# number of frames collected at each motor position, these are summed. None finds the number
# from the motor positions.
FRAMES_PER_POSITION = None

# detector region to use, (row_min, row_max, column_min, column_max). None uses all of it.
ROI = None

# "dark" subtracts the mean of the dark frames of the scan, "none" subtracts nothing, "auto"
# is "dark" when the scan has dark files
BACKGROUND = "auto"

# size (detector pixels) of the median filter that takes out single hot readouts. 0 for none.
MEDIAN = 3

# subtract the median of each detector row from the row (the rows of the gh2 camera shift up
# and down together from frame to frame). Set it to False when the signal fills more than
# half of the width of the detector.
STRIPES = True

# sigma (detector pixels) of the Gaussian that the frames are smoothed with. This is the
# resolution of the maps. A larger value takes away more noise: 20 to 40 is needed with one
# frame at each motor position, 10 is enough with 10 frames at each position.
SMOOTH = 30.0

# the frames are binned by this many pixels in each direction before they are smoothed. The
# maps have this pixel size. Keep it well below SMOOTH.
BINNING = 4

# number of neighbouring frames that are averaged (an odd number). 3 lowers the noise when
# the rocking curve is several steps wide, but widens the curve by about a step.
FRAMES = 1

# a readout is signal when it is this many times the noise above the background
SNR = 3.0

# and when it hangs together with other such readouts in a group of at least this many
# detector pixels (summed over the frames that the group is in). None sets it from SMOOTH,
# to a few times the size of a patch of noise. 0 keeps all the groups.
MIN_SIZE = None

# replace results that already exist
OVERWRITE = False

# =============================================================================================

os.makedirs(OUT_DIR, exist_ok=True)

for scan_id in SCAN_IDS:
    name = pipeline.output_name(DATA_DIR, scan_id)
    pipeline.log(f"=== {name} ===")
    base = os.path.join(OUT_DIR, name + "_weak")
    if os.path.exists(base + "_maps.h5") and not OVERWRITE:
        raise FileExistsError(f"{base}_maps.h5 already exists, set OVERWRITE = True")

    dset = pipeline.load(DATA_DIR, scan_id, MOTORS, ROI, 1, FRAMES_PER_POSITION)
    x, xlabel = dset.motors[0].ravel(), pipeline.motor_label(dset, 0)
    stack = pipeline.smoothed_frames(
        dset, BACKGROUND, ROI, BINNING, SMOOTH, MEDIAN, STRIPES
    )
    residual, sigma, background = pipeline.weak_signal(stack, FRAMES)

    # the smallest group of readouts that is kept, in pixels of the binned frames. A patch
    # of noise is about as large as the Gaussian that the frames are smoothed with.
    min_size = 10 * 2 * np.pi * SMOOTH**2 if MIN_SIZE is None else MIN_SIZE
    maps = pipeline.weak_maps(residual, sigma, x, SNR, int(min_size / BINNING**2))
    mask, sizes = maps["mask"], maps.pop("group_sizes")
    kept = maps.pop("kept")
    pipeline.log(
        f"{len(sizes)} groups of readouts above {SNR:g} sigma, the largest of "
        f"{sizes.max(initial=0) * BINNING**2} pixels, {np.sum(sizes * BINNING**2 >= min_size)} "
        f"of at least {min_size:.0f} pixels are kept"
    )
    pipeline.log(f"{100 * mask.mean():.1f} % of the detector holds signal")
    if not mask.any():
        pipeline.log(
            "NO SIGNAL: nothing is above the noise. Try a larger SMOOTH or FRAMES = 3"
        )
        continue

    # the rocking curve of the grain: the frames summed over the pixels with signal
    curve, noise = pipeline.weak_curve(residual, sigma, mask, BINNING)
    fwhm, fit = pipeline.fit_profile(x, curve)
    peak = x[np.argmax(curve)]
    widths = maps["fwhm"][mask]
    pipeline.log(
        f"rocking curve of the pixels with signal: peak at {xlabel} = {peak:.6g}"
    )
    pipeline.log(
        f"  highest point {curve.max():.4g} counts, noise {noise[0]:.4g} counts"
    )
    step = np.ptp(x) / (len(x) - 1)
    pipeline.log(f"  FWHM of the Gaussian fit {fwhm:.4g} (motor step {step:.4g})")
    pipeline.log(
        f"  centre of mass of the pixels: {np.nanmin(maps['com']):.6g} to "
        f"{np.nanmax(maps['com']):.6g}, median FWHM of a pixel {np.median(widths):.4g}"
    )
    if np.median(widths) == 0:
        pipeline.log(
            "  most pixels hold signal in a single frame: the rocking curve of a pixel is "
            "narrower than the motor step, its width can not be measured with this step"
        )

    # save the maps (.h5) and the figures (.png)
    with h5py.File(base + "_maps.h5", "w") as f:
        for key, value in maps.items():
            f[key] = value
        f["noise"], f["background"] = sigma, background
        f["frames"], f["kept"] = residual, kept
        f["curve"], f["curve_noise"], f["curve_fit"] = curve, noise, fit
        f["motors"] = dset.motors
        f.attrs["curve_fwhm"] = fwhm
        f.attrs["binning"] = BINNING
        f.attrs["motor_names"] = json.dumps(dset.scan_params["motor_names"])
        f.attrs["settings"] = json.dumps(
            {k: v for k, v in globals().items() if k.isupper()}
        )
    pipeline.log(f"saved {base}_maps.h5")

    def full(image):
        # a map at the size of the detector, for the axes of the figure
        """Repeat a binned map to the size of the detector, for the axes of the figure."""
        return np.repeat(np.repeat(image, BINNING, axis=0), BINNING, axis=1)

    panels = [
        dict(
            image=full(maps["intensity"]),
            title="summed intensity",
            cmap="magma",
            label="counts",
        ),
        dict(
            image=full(maps["com"]), title=f"centre of mass {xlabel}", label="degrees"
        ),
        dict(
            image=full(maps["fwhm"]),
            title=f"FWHM {xlabel}",
            cmap="plasma",
            label="degrees",
        ),
        dict(
            image=full(maps["significance"]),
            title="highest readout",
            cmap="magma",
            label="sigma",
        ),
    ]
    pipeline.figure(
        panels, base + ".png", suptitle=f"{name}: {dset.scan_params['scan_command']}"
    )
    pipeline.curve_figure(
        x,
        xlabel,
        curve,
        noise,
        fit,
        fwhm,
        base + "_curve.png",
        suptitle=f"{name}: rocking curve",
    )
    row0, column0 = (ROI[0], ROI[2]) if ROI else (0, 0)
    rows, columns = residual.shape[1] * BINNING, residual.shape[2] * BINNING
    extent = (column0 - 0.5, column0 + columns - 0.5, row0 + rows - 0.5, row0 - 0.5)
    pipeline.frames_figure(
        x,
        xlabel,
        residual / sigma,
        int(np.argmax(curve)),
        extent,
        base + "_frames.png",
        suptitle=f"{name}: the frames in units of the noise, background removed",
    )
