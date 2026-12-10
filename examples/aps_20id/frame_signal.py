"""Is there any signal above the noise in the frames of a scan?

For scans where it is not clear that anything diffracts, e.g a rocking scan (samRx) over a
weak reflection, where the signal is a few counts on a noise of a few counts but much larger
than a single pixel. Nothing is thresholded. Each frame has the dark subtracted, single hot
readouts are taken out with a median filter, the offsets of the detector rows are removed
(STRIPES) and the frame is binned and smoothed with a Gaussian (SMOOTH), which takes away the
noise of the single pixels and keeps what is larger.

Two things are then looked at over the scan.

The track: the place (row and column) of the maximum of each smoothed frame as it is. Without
signal the maximum sits where the background is highest and scatters around that place. In
the frames where it moves away, something else is higher than the background.

The significance: the part that is the same in all the frames (the median frame of the scan,
scaled to each frame since the beam changes in intensity) is subtracted, and what is left is
divided by the noise of each pixel, which is measured as the scatter of that pixel over the
scan. This shows what changes over the scan, in units of the noise. It is drawn against the
scan and the detector row (and column), where a signal that stays over some frames at the
same place shows as a streak, and these metrics are made of it for each frame:

    most significant pixel   its value, with a threshold from the frames of the scan
    distance to the next     how far the most significant pixel moves between neighbouring
    frame                    frames. In noise it is anywhere, a signal keeps it in place.
    area above 3 sigma       the number of pixels above LEVEL. This and the next two are
                             the ones that show a weak, wide signal best.
    largest connected area   the largest patch of pixels above LEVEL that hang together,
                             and the intensity (summed significance) of that patch
    spread, skewness         of the values of the frame. A signal in a part of the frame
                             makes the distribution wider and gives it a tail.
    gradient                 how steep the frame is on average, a signal adds edges
    correlation with the     how alike the frame is to the frame before it. Noise is not
    frame before             alike between two frames, a signal that stays is.

A frame stands out in a metric when it is more than DETECTION times the scatter between the
frames away from the median frame. One metric in one frame can be chance, several metrics in
the same frame or in neighbouring frames are not.

For each scan it writes to OUT_DIR:

    <sample>_<scan>_signal.png   the track, the significance over the scan and the detector
    <sample>_<scan>_frames.png   the significance images of the frames around the strongest
    <sample>_<scan>_metrics.png  all the metrics over the scan
    <sample>_<scan>_signal.h5    the track, the metrics and the images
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

# detector region to use, (row_min, row_max, column_min, column_max). None uses all of it.
ROI = None

# "dark" subtracts the mean of the dark frames of the scan, "none" subtracts nothing, "auto"
# is "dark" when the scan has dark files
BACKGROUND = "auto"

# size (detector pixels) of the median filter that takes out single hot readouts. 0 for none.
MEDIAN = 3

# sigma (detector pixels) of the Gaussian that the frames are smoothed with. A larger value
# takes away more noise, but also a signal that is smaller than it. For the weak reflections
# of the grains (a patch of some hundred pixels) 20 to 40 is needed when one frame is taken
# at each motor position, 10 is enough with 10 frames at each position.
SMOOTH = 30.0

# subtract the median of each detector row from the row. The rows of the gh2 camera shift up
# and down together from frame to frame, these stripes are much stronger than a weak signal.
# Set it to False when the signal fills more than half of the width of the detector.
STRIPES = True

# the frames are binned by this many pixels in each direction before they are smoothed, to
# keep all the frames in memory. Keep it well below SMOOTH.
BINNING = 4

# number of neighbouring frames that are averaged (an odd number). A signal that stays over
# several steps of the scan shows better when this is about that number of steps.
FRAMES = 1

# the static part is scaled to each frame before it is subtracted, for a beam that changes
# in intensity over the scan. False subtracts it as it is.
SCALE_STATIC = True

# number of principal components of the frames to remove after the static part, for
# patterns that come and go over the scan (e.g a background that changes shape). Start with 0:
# a signal that is there in many frames can be removed as well.
COMPONENTS = 0

# a frame stands out in a metric when it is this many times the scatter between the frames
# away from the median frame
DETECTION = 5.0

# the significance above which a pixel counts as bright, for the area metrics
LEVEL = 3.0

# the probability that a scan of only noise is reported to hold signal, for the metrics with
# a threshold from the statistics of noise
FALSE_ALARM = 0.01

# =============================================================================================

os.makedirs(OUT_DIR, exist_ok=True)

for scan_id in SCAN_IDS:
    name = pipeline.output_name(DATA_DIR, scan_id)
    pipeline.log(f"=== {name} ===")

    dset = pipeline.load(DATA_DIR, scan_id, MOTORS, ROI, None, FRAMES_PER_POSITION)
    stack = pipeline.smoothed_frames(
        dset, BACKGROUND, ROI, BINNING, SMOOTH, MEDIAN, STRIPES
    )
    signal = pipeline.frame_signal(
        stack, FRAMES, SCALE_STATIC, COMPONENTS, DETECTION, FALSE_ALARM, LEVEL
    )
    metrics = signal.pop("metrics")

    frames = len(stack)
    if dset.motors.shape[0] == 1:
        x, xlabel = dset.motors[0].ravel(), pipeline.motor_label(dset, 0)
    else:
        x, xlabel = np.arange(frames), "frame number"

    # places and distances in detector pixels
    row0, column0 = (ROI[0], ROI[2]) if ROI else (0, 0)
    for key in ("track_row", "row", "usual_row", "area_row"):
        signal[key] = (signal[key] + 0.5) * BINNING - 0.5 + row0
    for key in ("track_column", "column", "usual_column", "area_column"):
        signal[key] = (signal[key] + 0.5) * BINNING - 0.5 + column0
    for metric in metrics:
        if metric["unit"] == "pixels" and "area" not in metric["name"]:
            metric["values"] = metric["values"] * BINNING
    metrics[1]["values"], metrics[2]["values"] = (
        signal["track_row"],
        signal["track_column"],
    )
    rows, columns = stack.shape[1] * BINNING, stack.shape[2] * BINNING
    extent = (column0 - 0.5, column0 + columns - 0.5, row0 + rows - 0.5, row0 - 0.5)

    away = metrics[0]["found"]
    lines = [
        f"{name}: {frames} frames of {dset.data.shape[0]} x {dset.data.shape[1]} pixels, "
        f"smoothed with {SMOOTH:g} pixels",
        f"  the maximum of the smoothed frame is usually at row {signal['usual_row']:.0f}, "
        f"column {signal['usual_column']:.0f} (median distance from there "
        f"{np.median(metrics[0]['values']):.0f} pixels)",
        f"  it is far from there in {away.sum()} frames"
        + (
            f": {xlabel} = " + ", ".join(f"{v:.6g}" for v in x[away])
            if away.any()
            else ""
        ),
        f"  metrics: frames more than {DETECTION:g} times the scatter from the median",
    ]
    for metric in metrics:
        deviation = metric["deviation"]
        signed = np.abs(deviation) if metric["two_sided"] else deviation
        i = int(np.argmin(deviation) if metric["low"] else np.argmax(signed))
        lines.append(
            f"    {metric['name']:<58} {metric['found'].sum():3d} frames, strongest "
            f"{deviation[i]:+6.1f} at {xlabel} = {x[i]:.6g}"
        )

    # the frames that stand out, and in how many groups of metrics (the metrics of one group
    # measure the same thing in different ways)
    groups = sorted({metric["group"] for metric in metrics})
    count = np.zeros(frames, dtype=int)
    for group in groups:
        count += np.any([m["found"] for m in metrics if m["group"] == group], axis=0)
    for i in np.flatnonzero(count):
        which = "; ".join(metric["name"] for metric in metrics if metric["found"][i])
        lines.append(
            f"  {xlabel} = {x[i]:.6g}: {which}. Largest area centred at row "
            f"{signal['area_row'][i]:.0f}, column {signal['area_column'][i]:.0f}"
        )
    several = count >= 2
    # neighbouring frames that each stand out in something
    # (frames that share no frame when neighbouring frames are averaged)
    neighbours = (count[FRAMES:] > 0) & (count[:-FRAMES] > 0)
    if several.any() or neighbours.any():
        frames_found = several.copy()
        frames_found[FRAMES:] |= neighbours
        frames_found[:-FRAMES] |= neighbours
        lines.append(
            f"  SIGNAL in {frames_found.sum()} of the {frames} frames, {xlabel} = "
            f"{x[frames_found].min():.6g} to {x[frames_found].max():.6g}"
        )
    elif count.any():
        lines.append(
            f"  POSSIBLE SIGNAL: {np.count_nonzero(count)} frame(s) stand out in one kind of "
            "metric, with no neighbour that stands out. This can be chance."
        )
    else:
        lines.append("  NO SIGNAL: no frame stands out in any metric")
    for line in lines:
        pipeline.log(line)

    # save the summary (.txt), the curves and images (.h5) and the figures (.png)
    base = os.path.join(OUT_DIR, name + "_signal")
    with open(base + ".txt", "w") as f:
        f.write("\n".join(lines) + "\n\n")
        f.write(f"# column 1: {xlabel}\n")
        f.write(
            "# columns 2 to 5: row and column of the maximum of the smoothed frame, row\n"
        )
        f.write("#   and column of the most significant pixel\n")
        f.write(
            "# then the deviation of each frame from the median frame, for the metrics:\n"
        )
        for number, metric in enumerate(metrics):
            f.write(f"#   column {number + 6}: {metric['name']}\n")
        places = ("track_row", "track_column", "row", "column")
        for i in range(frames):
            where = " ".join(f"{signal[key][i]:.0f}" for key in places)
            values = " ".join(f"{metric['deviation'][i]:.2f}" for metric in metrics)
            f.write(f"{x[i]:.6f} {where} {values}\n")
    with h5py.File(base + ".h5", "w") as f:
        for key, value in signal.items():
            f[key] = value
        for number, metric in enumerate(metrics):
            group = f.create_group(f"metrics/{number}")
            group.attrs["name"], group.attrs["unit"] = metric["name"], metric["unit"]
            for key in ("values", "deviation", "found"):
                group[key] = metric[key]
        f["motors"] = dset.motors
        f.attrs["motor_names"] = json.dumps(dset.scan_params["motor_names"])
        f.attrs["settings"] = json.dumps(
            {k: v for k, v in globals().items() if k.isupper()}
        )
    pipeline.log(f"saved {base}.txt and {base}.h5")
    pipeline.signal_figure(
        x,
        xlabel,
        signal,
        away,
        extent,
        base + ".png",
        suptitle=f"{name}: {dset.scan_params['scan_command']}",
    )
    pipeline.frames_figure(
        x,
        xlabel,
        stack,
        signal["strongest"] if not count.any() else int(np.argmax(count)),
        extent,
        os.path.join(OUT_DIR, name + "_frames.png"),
        suptitle=f"{name}: significance of the frames, static part removed",
    )
    pipeline.metrics_figure(
        x,
        xlabel,
        metrics,
        DETECTION,
        os.path.join(OUT_DIR, name + "_metrics.png"),
        suptitle=f"{name}: metrics of each frame",
    )
