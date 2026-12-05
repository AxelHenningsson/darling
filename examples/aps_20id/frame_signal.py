"""Is there any signal above the noise in the frames of a scan?

For scans where it is not clear that anything diffracts, e.g a rocking scan (samRx) over a
weak reflection. The frames are not thresholded: each frame is summed over the detector after
the background is subtracted and the sum is compared to its noise, so that a signal that is
too weak to see in the single pixels still shows. Two numbers are made for each frame:

    summed intensity   the frame minus the background, summed over the detector (or ROI). Its
                       noise is the scatter of this sum between the dark frames or between
                       the frames of the scan, the larger one. This finds weak signal that is
                       spread over many pixels.
    bright pixels      the number of pixels that are far above their own noise, compared to
                       the other frames of the scan. This finds signal in a few pixels.

A frame holds signal when one of the two is more than DETECTION times its noise above zero.
A summed intensity that is above the noise in all the frames by the same amount is not a
reflection but a background that comes with the beam (e.g scattering from air).

For each scan it writes to OUT_DIR:

    <sample>_<scan>_signal.png   the two curves, the strongest frame and the mean frame
    <sample>_<scan>_signal.h5    the curves, the images and the background
    <sample>_<scan>_signal.txt   the summary and the values of each frame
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
DATA_DIR = "/home/s20a/cretton_dec26/gh2/test_gh2_10000"

# the scans to process, one after the other. A scan is the number of its file.
SCAN_IDS = ["522"]

# folder to write the results to
OUT_DIR = "/home/s20a/cretton_dec26_analysis/analysis/signal"

# the scanned motor(s) in the order of the motor dimensions, e.g ["samRx"].
# None finds them from the data.
MOTORS = None

# number of frames collected at each motor position, these are summed. None finds the number
# from the motor positions.
FRAMES_PER_POSITION = None

# detector region to sum over, (row_min, row_max, column_min, column_max). None uses all of
# it. A weak signal shows better in a region that is not much larger than the signal.
ROI = None

# where the background and the noise are taken from:
#   "dark"  the dark frames in the dark_before / dark_after files of the scan
#   "scan"  the scan itself: the background of a pixel is its median over the scan and the
#           noise is the scatter of the frames around the median frame. This needs signal in
#           less than half of the frames, and does not see what is the same in all frames.
#   "auto"  "dark" when the scan has dark frames, else "scan"
BACKGROUND = "auto"

# a frame holds signal when it is more than this many times the noise above the background
DETECTION = 5.0

# a pixel is counted as bright when it is this many times its noise above its background
PIXEL_SNR = 5.0

# =============================================================================================

os.makedirs(OUT_DIR, exist_ok=True)

for scan_id in SCAN_IDS:
    name = pipeline.output_name(DATA_DIR, scan_id)
    pipeline.log(f"=== {name} ===")

    dset = pipeline.load(DATA_DIR, scan_id, MOTORS, ROI, None, FRAMES_PER_POSITION)
    signal = pipeline.frame_signal(dset, BACKGROUND, ROI, PIXEL_SNR)

    total = signal["total"].ravel()
    significance = signal["significance"].ravel()
    bright = signal["bright"].ravel()
    bright_significance = signal["bright_significance"].ravel()
    frames = total.size
    if dset.motors.shape[0] == 1:
        x, xlabel = dset.motors[0].ravel(), pipeline.motor_label(dset, 0)
    else:
        x, xlabel = np.arange(frames), "frame number"

    if signal["reference"] == "dark":
        reference = f"zero is the mean of the {signal['dark_frames']} dark frames"
    else:
        reference = "zero is the median frame of the scan"
    best, best_bright = signal["strongest"], int(np.argmax(bright_significance))
    found = significance > DETECTION
    found_bright = bright_significance > DETECTION
    lines = [
        f"{name}: {frames} frames of {dset.data.shape[0]} x {dset.data.shape[1]} pixels",
        f"  noise of the summed intensity of a frame   {signal['noise']:.4g} counts ({reference})",
        f"  scatter between the frames of the scan     {signal['scan_noise']:.4g} counts",
        f"  median summed intensity of the frames      {np.median(total):.4g} counts"
        f"   ({np.median(significance):.2f} sigma)",
        f"  strongest frame                            {total[best]:.4g} counts"
        f"   ({significance[best]:.2f} sigma) at {xlabel} = {x[best]:.6g}",
        f"  smallest sum that would be found           {DETECTION * signal['noise']:.4g} counts",
        f"  most pixels above {PIXEL_SNR:g} sigma                  {bright[best_bright]:.0f}"
        f" (median {np.median(bright):.0f}, {bright_significance[best_bright]:.2f} sigma)"
        f" at {xlabel} = {x[best_bright]:.6g}",
    ]
    if found.any() or found_bright.any():
        lines.append(
            f"  SIGNAL: {found.sum()} of the {frames} frames are above {DETECTION:g} sigma in "
            f"the summed intensity, {found_bright.sum()} in the number of bright pixels"
        )
        if found.sum() > frames / 2:
            lines.append(
                "  the summed intensity is above the noise in most of the frames: this is a "
                "background that comes with the beam, look at the curve for a peak on top of it"
            )
    else:
        lines.append(f"  NO SIGNAL: no frame is above {DETECTION:g} sigma")
    for line in lines:
        pipeline.log(line)

    # save the summary (.txt), the curves and images (.h5) and a figure (.png)
    base = os.path.join(OUT_DIR, name + "_signal")
    with open(base + ".txt", "w") as f:
        f.write("\n".join(lines) + "\n\n")
        f.write(f"# {xlabel}, summed intensity (counts), sigma, bright pixels, sigma\n")
        for row in zip(x, total, significance, bright, bright_significance):
            f.write("{:.6f} {:.6g} {:.3f} {:.0f} {:.3f}\n".format(*row))
    with h5py.File(base + ".h5", "w") as f:
        for key, value in signal.items():
            f[key] = value
        f["motors"] = dset.motors
        f.attrs["motor_names"] = json.dumps(dset.scan_params["motor_names"])
        f.attrs["settings"] = json.dumps({k: v for k, v in globals().items() if k.isupper()})
    pipeline.log(f"saved {base}.txt and {base}.h5")
    pipeline.signal_figure(
        x,
        xlabel,
        signal,
        DETECTION,
        PIXEL_SNR,
        base + ".png",
        suptitle=f"{name}: {dset.scan_params['scan_command']}",
    )
