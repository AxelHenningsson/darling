"""Is there any signal above the noise in the frames of a scan?

For scans where it is not clear that anything diffracts, e.g a rocking scan (samRx) over a
weak reflection, where the signal may be small and only there in a few frames. The frames
are not thresholded. Each frame has its background subtracted and is then searched with
small boxes: the frame is summed over a box of a few pixels around each pixel, which adds up
a signal that is spread over the box while the noise averages out. The highest box of a
frame, in units of the noise of the boxes, is the local significance of the frame.

Pure noise also has a highest box (about 5 to 6 sigma on a large detector), so the frames
are compared to each other: a frame holds signal when its highest box is above what noise
reaches in the scan (the threshold is set from the frames of the scan, so that a scan of only
noise gives a signal with a probability of FALSE_ALARM). A real signal also stays at the same
place on the detector in the frames next to it, the place is given for each frame.

For each scan it writes to OUT_DIR:

    <sample>_<scan>_signal.png   the local significance of each frame and where it is on
                                 the detector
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

# detector region to search, (row_min, row_max, column_min, column_max). None uses all of it.
ROI = None

# where the background and the noise of each pixel are taken from:
#   "dark"  the dark frames in the dark_before / dark_after files of the scan
#   "scan"  the scan itself: the background of a pixel is its median over the scan. This
#           also removes a background that comes with the beam, but needs signal in less
#           than half of the frames (a signal that is there in all the frames is removed).
#   "auto"  "dark" when the scan has dark frames, else "scan"
BACKGROUND = "auto"

# the side lengths (pixels) of the boxes that the frames are searched with. A signal shows
# best in a box of its own size.
BOX_SIZES = (2, 6, 20)

# number of neighbouring frames that are summed before the search (an odd number). A signal
# that stays over several steps of the scan shows better when this is about the number of
# steps that it stays for, a signal in a single frame shows best with 1.
FRAMES = 1

# the probability that a scan of only noise is reported to hold signal. The threshold for the
# highest box of a frame is set from this and from the frames of the scan.
FALSE_ALARM = 0.01

# a single pixel counts for at most this many times its noise, so that one hot readout (e.g
# a cosmic ray) does not make a box significant
PIXEL_CLIP = 5.0

# =============================================================================================

os.makedirs(OUT_DIR, exist_ok=True)

for scan_id in SCAN_IDS:
    name = pipeline.output_name(DATA_DIR, scan_id)
    pipeline.log(f"=== {name} ===")

    dset = pipeline.load(DATA_DIR, scan_id, MOTORS, ROI, None, FRAMES_PER_POSITION)
    signal = pipeline.frame_signal(
        dset, BACKGROUND, ROI, BOX_SIZES, PIXEL_CLIP, FALSE_ALARM, FRAMES
    )

    frames = signal["peak"].shape[1]
    if dset.motors.shape[0] == 1:
        x, xlabel = dset.motors[0].ravel(), pipeline.motor_label(dset, 0)
    else:
        x, xlabel = np.arange(frames), "frame number"

    found = signal["peak"] > signal["threshold"][:, None]
    lines = [
        f"{name}: {frames} frames of {dset.data.shape[0]} x {dset.data.shape[1]} pixels, "
        f"background from the {signal['reference']}"
    ]
    for s, size in enumerate(BOX_SIZES):
        i = int(np.argmax(signal["peak"][s]))
        peak, row, column = signal["peak"][s, i], signal["row"][s, i], signal["column"][s, i]
        lines += [
            f"  boxes of {size} x {size} pixels",
            f"    highest box of a frame, median of the frames   "
            f"{np.median(signal['peak'][s]):.2f} sigma",
            f"    threshold for signal                           "
            f"{signal['threshold'][s]:.2f} sigma",
            f"    strongest frame                                {peak:.2f} sigma at "
            f"{xlabel} = {x[i]:.6g}, row {row}, column {column}"
            f" (chance that this is noise: {signal['chance'][s, i]:.2g})",
            f"    frames with signal                             {found[s].sum()}",
            f"    mean of all the frames                         "
            f"{signal['mean_peak'][s]:.2f} sigma "
            f"at row {signal['mean_row'][s]}, column {signal['mean_column'][s]}",
        ]
    any_size = found.any(axis=0)
    if any_size.any():
        lines.append(
            f"  SIGNAL in {any_size.sum()} of the {frames} frames, {xlabel} = "
            f"{x[any_size].min():.6g} to {x[any_size].max():.6g}"
        )
    else:
        lines.append("  NO SIGNAL: no frame is above the threshold")
    for line in lines:
        pipeline.log(line)

    # save the summary (.txt), the curves and images (.h5) and a figure (.png)
    base = os.path.join(OUT_DIR, name + "_signal")
    with open(base + ".txt", "w") as f:
        f.write("\n".join(lines) + "\n\n")
        for s, size in enumerate(BOX_SIZES):
            f.write(f"# boxes of {size} x {size} pixels\n")
            f.write(f"# {xlabel}, highest box (sigma), chance that it is noise, row, column\n")
            columns = ("peak", "chance", "row", "column")
            for row in zip(x, *(signal[key][s] for key in columns)):
                f.write("{:.6f} {:.3f} {:.2g} {} {}\n".format(*row))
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
        ROI,
        base + ".png",
        suptitle=f"{name}: {dset.scan_params['scan_command']}",
    )
