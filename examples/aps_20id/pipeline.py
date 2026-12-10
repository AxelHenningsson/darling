"""Shared steps of the APS 20-ID batch analysis scripts.

Each of the analysis scripts (rocking.py, mosa.py, strain.py, strain_mosa.py) sets its
parameters at the top and then calls the functions in this file, in this order:

    load               load the scan (and only the detector roi that is asked for)
    remove_background  subtract the background (dark frames or a noise estimate) and
                       threshold the noise
    analyse            centre of mass and covariance of each pixel over the scanned motors,
                       peak segmentation and optionally a Gaussian fit of each pixel
    save               write the cleaned data as .dar5 and the maps as .h5
    figure             write an overview figure as .png
    scan_figure        write the intensity over the scanned motors as .png

The functions work for 1D, 2D and 3D scans alike.
"""

import json
import os
import time

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import (
    binary_erosion,
    center_of_mass,
    gaussian_filter,
    label,
    map_coordinates,
    median_filter,
    uniform_filter1d,
)

import darling

# the h5 group of the sample stage motors
SAMPLE_STAGE = "instrument/SMS"


def log(message):
    """Print a message with the time of day in front.

    Args:
        message (:obj:`str`): The message to print.
    """
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load(data_dir, scan_id, motors, roi, ndim, frames_per_position=None):
    """Load a scan into a darling data set.

    Args:
        data_dir (:obj:`str`): Folder holding the scan files of one sample.
        scan_id (:obj:`str`): The scan to load, see darling.io.reader.APSScan.
        motors (:obj:`list` of :obj:`str`): The scanned motors, or None to find them.
        roi (:obj:`tuple` of :obj:`int`): row_min, row_max, column_min, column_max or None.
        ndim (:obj:`int`): The expected number of scanned motors, 1, 2 or 3. None accepts any.
        frames_per_position (:obj:`int`): The number of frames collected at each motor
            position, these are summed. None finds it from the motor positions.

    Returns:
        :obj:`darling.DataSet`: The data set, with data of shape=(rows, columns, *scan_shape)
            and motors of shape=(ndim, *scan_shape).
    """
    reader = darling.io.reader.APSScan(
        data_dir, motor_names=motors, frames_per_position=frames_per_position
    )
    dset = darling.DataSet(reader, scan_id=scan_id, roi=roi, verbose=False)
    found = len(dset.scan_params["motor_names"])
    if ndim is not None and found != ndim:
        raise ValueError(
            f"Expected a {ndim}D scan but scan {scan_id} has {found} scanned motor(s): "
            f"{dset.scan_params['motor_names']}. Set MOTORS to select the scanned motors."
        )
    log(f"loaded {dset.scan_params['scan_command']}")
    log(f"scanned motors: {dset.scan_params['motor_names']}")
    repeats = dset.scan_params["frames_per_position"]
    if repeats > 1:
        log(f"summed {repeats} frames at each motor position")
    for motor, followers in dset.scan_params.get("coupled_motors", {}).items():
        log(f"moving together with {motor}: {followers}")
    for motor, info in dset.scan_params.get("stepped_by", {}).items():
        how = (
            "the mean of its readback at each step"
            if info["positions"] == "mean"
            else "a straight line through its readback, which does not change steadily"
        )
        log(
            f"the steps of {motor} were found from {info['motor']}, its positions are {how}"
        )
        axis = dset.scan_params["motor_names"].index(motor)
        values = np.unique(dset.motors[axis])
        log(
            f"{os.path.basename(motor)} positions: {np.array2string(values, precision=6)}"
        )
    log(
        f"data shape {dset.data.shape}, {dset.data.dtype}, {dset.data.nbytes / 1e9:.2f} GB"
    )
    return dset


def scan_background(data, low=0.15, high=0.60, chunk=64):
    """Background and noise of each pixel from its own values over the scan.

    A pixel diffracts in a small share of the frames of a scan. Its other frames measure its
    background with the beam on, in many more frames than the dark files hold. The values of
    each pixel are sorted and the ones between the quantiles low and high are used, so the
    frames where the pixel diffracts do not count. The mean and the standard deviation of that
    band are converted to those of the full distribution, taken as a normal one.

    Args:
        data (:obj:`numpy.ndarray`): The frames, of shape=(rows, columns, ...).
        low (:obj:`float`): Lower quantile of the band.
        high (:obj:`float`): Upper quantile of the band. Must be below the share of frames in
            which a pixel does not diffract.
        chunk (:obj:`int`): Number of detector rows that are sorted at a time.

    Returns:
        :obj:`tuple` of :obj:`numpy.ndarray`: The mean and the standard deviation of the
            background, both of shape=(rows, columns).
    """
    frames = data.reshape(*data.shape[:2], -1)
    n = frames.shape[2]
    first, last = int(low * n), max(int(high * n), int(low * n) + 2)
    # the same band of a standard normal distribution gives the conversion factors
    normal = np.sort(
        np.random.default_rng(0).standard_normal(400 * n).reshape(400, n), axis=1
    )
    band = normal[:, first:last]
    shift, scale = band.mean(), band.std(axis=1).mean()
    mean = np.zeros(frames.shape[:2], dtype=np.float64)
    sigma = np.zeros(frames.shape[:2], dtype=np.float64)
    for start in range(0, frames.shape[0], chunk):
        values = np.sort(frames[start : start + chunk].astype(np.float32), axis=2)[
            ..., first:last
        ]
        sigma[start : start + chunk] = values.std(axis=2) / scale
        mean[start : start + chunk] = (
            values.mean(axis=2) - shift * sigma[start : start + chunk]
        )
    return mean, sigma


def remove_background(dset, mode, snr, roi, stripes=False, smooth_rows=0):
    """Threshold the noise and subtract the background, in place.

    Args:
        dset (:obj:`darling.DataSet`): The data set to clean.
        mode (:obj:`str`): One of "scan", "dark", "estimate", "auto" or "none". "scan" takes
            the background of each pixel from its own values over the scan, see
            :func:`scan_background`. It needs each pixel to diffract in less than about a
            third of the frames.
        smooth_rows (:obj:`int`): Average this many detector rows (the direction along the
            beam) before the noise is thresholded. The line beam smears a point of the sample
            over about ten rows of the gh2 camera, so up to 8 rows costs no resolution.
        snr (:obj:`tuple` of :obj:`float`): Primary and secondary signal to noise threshold.
        roi (:obj:`tuple` of :obj:`int`): The detector roi that the data was loaded with.
        stripes (:obj:`bool`): Remove the offset of each detector row in each frame before
            the noise is thresholded. The rows of the gh2 camera shift up and down together
            from frame to frame. The offset of a row is the median of the row above the
            background, so the signal must fill less than half of the width that is loaded.

    Returns:
        :obj:`tuple` of :obj:`numpy.ndarray`: The mean and the standard deviation of the
            background, both of shape=(rows, columns). None, None when mode is "none".
    """
    reader, scan_id = dset.reader, dset.scan_params["scan_id"]

    if mode == "auto":
        has_darks = len(reader.config.get_dark_files(scan_id)) > 0
        mode = "dark" if has_darks else "estimate"

    if mode == "none":
        log("background: none, the data is left as it is")
        return None, None
    elif mode == "dark":
        dark_files = reader.config.get_dark_files(scan_id)
        mean, sigma = reader.dark(scan_id, roi=roi, return_std=True)
        # the data is the sum of several frames per motor position, so is its background.
        repeats = dset.scan_params.get("frames_per_position", 1)
        mean, sigma = mean * repeats, sigma * np.sqrt(repeats)
        log(f"background: mean of the dark frames in {len(dark_files)} dark file(s)")
        names = [os.path.basename(f) for f in dark_files]
        log(
            f"background: darks from {', '.join(names[:4])}{' ...' if len(names) > 4 else ''}"
        )
    elif mode == "scan":
        mean, sigma = scan_background(dset.data)
        log(
            "background: level and noise of each pixel from its own values over the scan"
        )
    elif mode == "estimate":
        mean, sigma = darling.properties.estimate_white_noise(dset.data)
        log("background: white noise estimated from the scan itself")

    mean = np.asarray(mean, dtype=np.float64)
    # a pixel that reads the same value in all dark frames gets a noise floor of one count.
    sigma = np.maximum(np.asarray(sigma, dtype=np.float64), 1.0)

    if stripes:
        # frame by frame, to not make a float copy of the data
        frames = dset.data.reshape(*dset.data.shape[:2], -1)
        limit = np.iinfo(frames.dtype).max if frames.dtype.kind in "ui" else np.inf
        spread = np.zeros(frames.shape[2])
        for i in range(frames.shape[2]):
            offset = np.median(frames[..., i] - mean, axis=1)
            spread[i] = offset.std()
            if frames.dtype.kind in "ui":
                offset = np.round(offset)
            frames[..., i] = np.clip(frames[..., i] - offset[:, None], 0, limit)
        log(
            f"removed the offsets of the detector rows, {spread.mean():.1f} counts (rms)"
        )

    if smooth_rows and smooth_rows > 1:
        frames = dset.data.reshape(*dset.data.shape[:2], -1)
        limit = np.iinfo(frames.dtype).max if frames.dtype.kind in "ui" else np.inf
        before, after = [], []
        for i in range(frames.shape[2]):
            residual = frames[..., i].astype(np.float32) - mean
            smooth = uniform_filter1d(
                residual, int(smooth_rows), axis=0, mode="nearest"
            )
            if i % max(1, frames.shape[2] // 20) == 0:
                before.append(_robust_sigma(residual[::4, ::4] / sigma[::4, ::4]))
                after.append(_robust_sigma(smooth[::4, ::4] / sigma[::4, ::4]))
            frames[..., i] = np.clip(np.round(smooth + mean), 0, limit)
        gain = float(np.mean(before) / max(np.mean(after), 1e-6))
        sigma = sigma / gain
        log(
            f"averaged {int(smooth_rows)} detector rows, noise lower by a factor {gain:.2f}"
        )

    darling.filters.snr_threshold(
        dset.data,
        mean,
        sigma,
        primary_threshold=snr[0],
        secondary_threshold=snr[1],
        copy=False,
    )
    dset.subtract(np.round(mean), dtype=dset.data.dtype)

    kept = np.count_nonzero(dset.data) / dset.data.size
    log(f"background: mean {mean.mean():.1f}, sigma {sigma.mean():.2f} counts")
    log(f"{100 * kept:.2f} % of the data is above the noise threshold")
    return mean, sigma


def analyse(dset, k, fit, min_intensity, min_region=0):
    """Compute the per-pixel maps of a (cleaned) data set.

    Args:
        dset (:obj:`darling.DataSet`): The data set to analyse.
        k (:obj:`int`): The number of peaks to keep per pixel.
        fit (:obj:`bool`): Fit a Gaussian to each pixel (1D and 2D scans only).
        min_intensity (:obj:`float`): Pixels with a summed intensity below this are masked.
        min_region (:obj:`int`): Pixels with signal that hang together in a region of fewer
            pixels than this are masked, e.g single pixels of noise away from the sample.

    Returns:
        :obj:`dict`: The maps, all with the detector shape=(rows, columns) as leading shape.

            - intensity: summed intensity over the scan.
            - mask: True where the summed intensity is above min_intensity (and nonzero).
            - com: centre of mass position of each scanned motor, shape=(rows, columns, ndim).
            - covariance: shape=(rows, columns, ndim, ndim).
            - fwhm: full width at half maximum along each motor, shape=(rows, columns, ndim).
            - peaks/<feature>: features of the k strongest peaks, shape=(rows, columns, k).
            - fit: Gaussian fit parameters, see fit_parameters for the names.
    """
    data, motors = dset.data, dset.motors
    ndim = motors.shape[0]
    maps = {}

    axes = tuple(range(2, data.ndim))
    maps["intensity"] = data.sum(axis=axes, dtype=np.float64)
    maps["mask"] = maps["intensity"] > max(min_intensity, 0)
    if min_region and min_region > 1:
        regions, number = label(maps["mask"])
        sizes = np.bincount(regions.ravel())
        sizes[0] = 0
        maps["mask"] = sizes[regions] >= min_region
        log(
            f"{np.sum(sizes >= min_region)} of the {number} regions with signal are kept"
        )
    log(f"{100 * maps['mask'].mean():.1f} % of the pixels hold signal")

    com, covariance = darling.properties.moments(data, motors)
    com = com.reshape(*data.shape[:2], ndim)
    covariance = covariance.reshape(*data.shape[:2], ndim, ndim)
    variance = np.clip(np.einsum("...ii->...i", covariance), 0, None)
    maps["com"] = com
    maps["covariance"] = covariance
    maps["fwhm"] = 2 * np.sqrt(2 * np.log(2)) * np.sqrt(variance)
    log("computed the centre of mass and covariance maps")

    peakmap = darling.properties.peaks(data, k=k, coordinates=motors)
    for feature in peakmap.keys():
        maps[f"peaks/{feature}"] = peakmap[feature]
    log(f"segmented the {k} strongest peaks of each pixel")

    if fit and ndim == 1:
        maps["fit"] = darling.properties.curvefit.fit_1D_gaussian(
            data, motors, mask=maps["mask"]
        )
        maps["fit_parameters"] = [
            "amplitude",
            "sigma",
            "mean",
            "background_slope",
            "background_intercept",
            "success",
        ]
        log(f"fitted a Gaussian to {maps['mask'].sum()} pixels")
    elif fit and ndim == 2:
        maps["fit"] = darling.properties.curvefit.fit_2D_gaussian(
            data, motors, mask=maps["mask"]
        )
        maps["fit_parameters"] = [
            "amplitude",
            "mean_0",
            "mean_1",
            "sigma_0",
            "sigma_1",
            "rho",
            "success",
        ]
        log(f"fitted a 2D Gaussian to {maps['mask'].sum()} pixels")
    elif fit:
        log("no Gaussian fit is available for 3D scans, skipping the fit")

    return maps


def _image_shift(image, reference):
    """The shift (rows, columns) of an image relative to a reference, by cross-correlation."""
    a = np.fft.rfft2(image - image.mean())
    b = np.fft.rfft2(reference - reference.mean())
    correlation = np.fft.fftshift(np.fft.irfft2(a * np.conj(b), s=image.shape))
    i, j = np.unravel_index(np.argmax(correlation), correlation.shape)

    def vertex(before, at, after):
        """Offset of the top of the parabola through three points, in fractions of a pixel."""
        curvature = before - 2 * at + after
        return 0.0 if curvature == 0 else 0.5 * (before - after) / curvature

    rows, columns = correlation.shape
    di = vertex(
        correlation[i - 1, j], correlation[i, j], correlation[(i + 1) % rows, j]
    )
    dj = vertex(
        correlation[i, j - 1], correlation[i, j], correlation[i, (j + 1) % columns]
    )
    return i + di - rows // 2, j + dj - columns // 2


def _interior_texture(image, min_pixels=2000):
    """The fine structure inside the sample in an image, without its outline.

    The outline of a grain is not a good mark for where the image is: its edge is blurred and
    which part of the edge diffracts changes with 2theta. The structure inside the grain is.
    The image is divided by a smoothed copy of itself, which takes out the outline and the slow
    shading, and only the part well inside the outline is kept.

    Returns:
        The texture image (zero outside the interior), or None when the interior is smaller
        than min_pixels.
    """
    smooth = gaussian_filter(image, 2)
    if not (smooth > 0).any():
        return None
    bright = smooth > 0.3 * np.percentile(smooth[smooth > 0], 99)
    regions, number = label(smooth > 0.3 * np.median(smooth[bright]))
    if number == 0:
        return None
    sizes = np.bincount(regions.ravel())
    sizes[0] = 0
    inside = regions == sizes.argmax()
    rows, columns = np.nonzero(inside)
    # a quarter of the height and a tenth of the width of the sample are left out at the edges
    size = [max(5, int(np.ptp(rows) // 4) | 1), max(5, int(np.ptp(columns) // 10) | 1)]
    core = binary_erosion(inside, structure=np.ones(size, dtype=bool))
    if core.sum() < min_pixels:
        return None
    contrast = (
        gaussian_filter(image, 1.0) / np.maximum(gaussian_filter(image, 12), 1e-9) - 1.0
    )
    return np.where(core, contrast, 0.0) * gaussian_filter(core.astype(np.float64), 6)


def _texture_correlation(image, reference):
    """The cross-correlation of two texture images around zero shift.

    Returns:
        The correlation in units of its own spread, of shape=(2 * reach[0] + 1,
        2 * reach[1] + 1) with zero shift in the middle, and the reach (rows, columns).
    """
    a, b = np.fft.rfft2(image), np.fft.rfft2(reference)
    correlation = np.fft.fftshift(np.fft.irfft2(a * np.conj(b), s=image.shape))
    centre = np.array(correlation.shape) // 2
    reach = np.minimum(centre - 1, [image.shape[0] // 4, image.shape[1] // 40])
    window = correlation[
        centre[0] - reach[0] : centre[0] + reach[0] + 1,
        centre[1] - reach[1] : centre[1] + reach[1] + 1,
    ]
    return (window - window.mean()) / window.std(), reach


def _texture_shift(image, reference):
    """The shift (rows, columns) between two texture images, searched around zero shift."""
    window, reach = _texture_correlation(image, reference)
    i, j = np.unravel_index(np.argmax(window), window.shape)

    def vertex(before, at, after):
        """Offset of the top of the parabola through three points, in fractions of a pixel."""
        curvature = before - 2 * at + after
        return 0.0 if curvature == 0 else 0.5 * (before - after) / curvature

    di = (
        vertex(window[i - 1, j], window[i, j], window[i + 1, j])
        if 0 < i < 2 * reach[0]
        else 0
    )
    dj = (
        vertex(window[i, j - 1], window[i, j], window[i, j + 1])
        if 0 < j < 2 * reach[1]
        else 0
    )
    return i + di - reach[0], j + dj - reach[1]


def _texture_line(textures, reference, positions):
    """The image shift per unit of the motor that lines up the textures of all the steps.

    One slope (rows, columns) is searched for all the steps together: the correlation of each
    step with the reference step is read at the shift that the slope gives it and these are
    added up. A step that registers badly on its own then adds noise but cannot pull the line.

    Returns:
        The slope (rows, columns) in pixels per unit of the motor.
    """
    steps = [
        k
        for k, texture in enumerate(textures)
        if texture is not None and k != reference
    ]
    offsets = np.array([positions[k] - positions[reference] for k in steps])
    windows = []
    for k in steps:
        window, reach = _texture_correlation(textures[k], textures[reference])
        windows.append(window)
    furthest = np.abs(offsets).max()
    # a quarter of a pixel at the furthest step along the rows, half a pixel along the columns
    row_slopes = np.arange(-reach[0], reach[0] + 0.125, 0.25) / furthest
    column_slopes = np.arange(-reach[1], reach[1] + 0.25, 0.5) / furthest
    score = np.zeros((len(row_slopes), len(column_slopes)))
    for window, offset in zip(windows, offsets):
        coordinates = np.meshgrid(
            row_slopes * offset + reach[0],
            column_slopes * offset + reach[1],
            indexing="ij",
        )
        score += map_coordinates(window, coordinates, order=1, mode="nearest")
    i, j = np.unravel_index(np.argmax(score), score.shape)
    return np.array([row_slopes[i], column_slopes[j]])


def align_steps(dset, axis, mode=True, min_fraction=0.15):
    """Shift the frames of each step of a motor such that the image stays in place, in place.

    When the objective is moved to a new 2theta the image of the sample lands at a slightly
    different place on the detector. A pixel then sees a different part of the sample at each
    2theta, which gives a false gradient in the strain over the sample (and wrong widths). All
    the frames of a step are moved back by the shift of its image, to the nearest pixel.

    The shift is a property of the instrument: it is the same number of pixels per degree of
    2theta from scan to scan (as long as the detector is binned the same). It is either
    measured on the scan or given:

    - True: the images of the steps (each summed over the other motors) are registered to the
      image of the brightest step by cross-correlation and each step gets its own shift. Steps
      that hold too little signal to be registered get the shift of the nearest step that
      could be. Only the fine structure inside the sample is used for this, not its outline
      (see _interior_texture); a sample that is too small for that is registered as a whole.
    - "line": as True, but a straight line is fitted through the shifts against the position
      of the motor and the steps get the shift of the line. This also gives a shift to the
      weak steps at the ends of a scan and removes the scatter of the registration.
    - (rows, columns): a fixed shift of the image in pixels per unit of the motor, e.g the
      slope that "line" printed for a scan with a strong signal. Nothing is measured.

    The data must have its background removed. A real gradient of the strain along the
    detector rows also moves the diffracting part of the sample from step to step: True and
    "line" take this for a shift of the image and remove it, a fixed shift does not.

    Args:
        dset (:obj:`darling.DataSet`): The cleaned data set of a 2D or 3D scan.
        axis (:obj:`int`): The scan dimension of the motor whose steps are aligned.
        mode (:obj:`bool`, :obj:`str` or :obj:`tuple` of :obj:`float`): True, "line" or the
            fixed shift (rows, columns) in pixels per unit of the motor.
        min_fraction (:obj:`float`): Steps with less than this fraction of the intensity of
            the brightest step are not registered.

    Returns:
        :obj:`numpy.ndarray`: The shift of the image at each step relative to the reference
            step in pixels (rows, columns), of shape=(steps, 2), before it was removed.
    """
    data = np.moveaxis(dset.data, 2 + axis, 2)  # rows, columns, steps, other motor(s)
    steps = data.shape[2]
    positions = np.moveaxis(dset.motors[axis], axis, 0).reshape(steps, -1).mean(axis=1)
    images = np.stack(
        [
            data[:, :, k].reshape(*data.shape[:2], -1).sum(axis=2, dtype=np.float64)
            for k in range(steps)
        ]
    )
    totals = images.sum(axis=(1, 2))
    reference = int(np.argmax(totals))
    measured = totals >= min_fraction * totals[reference]
    motor = motor_label(dset, axis)
    fixed = not isinstance(mode, (bool, str))

    if fixed:
        slope = np.asarray(mode, dtype=np.float64)
        if slope.shape != (2,):
            raise ValueError(
                "The fixed image shift is (rows, columns) in pixels per unit"
            )
        shifts = (positions - positions[reference])[:, None] * slope[None, :]
        log(
            f"fixed image shift of {slope[0]:.0f} rows and {slope[1]:.0f} columns "
            f"per unit of {motor}"
        )
    elif mode is True or mode == "line":
        shifts = np.zeros((steps, 2))
        known = np.flatnonzero(measured)
        textures = [
            _interior_texture(images[k]) if measured[k] else None for k in range(steps)
        ]
        if textures[reference] is not None:
            # steps without enough interior are left to the line or to their neighbours
            measured &= np.array([texture is not None for texture in textures])
            known = np.flatnonzero(measured)
            for k in known:
                shifts[k] = _texture_shift(textures[k], textures[reference])
            log(
                "the steps are registered on the structure inside the sample, not on its outline"
            )
        else:
            brightest = images[reference] / images[reference].max()
            for k in known:
                shifts[k] = _image_shift(images[k] / images[k].max(), brightest)
            log(
                "the sample is too small to register on its inside, the whole image is used"
            )
        registered = shifts.copy()
        if mode == "line" and len(known) >= 3:
            if textures[reference] is not None:
                slope = _texture_line(textures, reference, positions)
            else:
                # weighted by the intensity of the steps, the weak steps register worst
                slope = np.array(
                    [
                        np.polyfit(
                            positions[known], registered[known, i], 1, w=totals[known]
                        )[0]
                        for i in range(2)
                    ]
                )
            shifts = (positions - positions[reference])[:, None] * slope[None, :]
            residual = registered - shifts
            scatter = (residual[known] - residual[reference]).std(axis=0)
            log(
                f"image shift per unit of {motor}: {slope[0]:.0f} rows and {slope[1]:.0f} "
                f"columns, the registered steps scatter by {scatter[0]:.1f} rows and "
                f"{scatter[1]:.1f} columns around this line"
            )
            log(
                f"to use this for other scans: ALIGN_STEPS = ({slope[0]:.0f}, {slope[1]:.0f})"
            )
        else:
            if mode == "line":
                log(
                    "fewer than 3 steps could be registered, each step keeps its own shift"
                )
            for k in np.flatnonzero(~measured):
                shifts[k] = shifts[known[np.argmin(np.abs(known - k))]]
    else:
        raise ValueError(
            f'ALIGN_STEPS is True, False, "line" or (rows, columns), not {mode!r}'
        )

    rows, columns = data.shape[:2]
    for k in range(steps):
        dr, dc = (int(v) for v in np.round(-shifts[k]))
        if dr == 0 and dc == 0:
            continue
        moved = np.zeros_like(data[:, :, k])
        source = data[
            max(-dr, 0) : rows - max(dr, 0), max(-dc, 0) : columns - max(dc, 0), k
        ]
        moved[max(dr, 0) : rows - max(-dr, 0), max(dc, 0) : columns - max(-dc, 0)] = (
            source
        )
        data[:, :, k] = moved
    log(
        f"image shift at each step of {motor}, relative to step {reference} (rows, columns):"
    )
    for k in range(steps):
        note = ""
        if not fixed and not measured[k]:
            note = "  (too weak to register"
            note += (
                ", from the line)"
                if mode == "line"
                else ", taken from the nearest step)"
            )
        log(f"  step {k}: {shifts[k, 0]:+6.1f} {shifts[k, 1]:+6.1f}{note}")
    return shifts


def masked(image, mask):
    """A float copy of a map with nan outside the mask."""
    out = np.array(image, dtype=np.float64)
    out[~mask] = np.nan
    return out


def mosa_rgb(com_2d, mask):
    """The rgb mosaicity map of two centre of mass maps.

    Args:
        com_2d (:obj:`numpy.ndarray`): Centre of mass maps of two motors, shape=(rows, columns, 2).
        mask (:obj:`numpy.ndarray`): Pixels to colour, shape=(rows, columns).

    Returns:
        The rgb map of shape=(rows, columns, 3), the colour key of shape=(512, 512, 3) and
        the motor grid of the colour key of shape=(2, 512, 512).
    """
    return darling.transforms.rgb(masked(com_2d, mask), norm="dynamic")


def scan_centre(dset, axis):
    """The centre of the range that a motor was scanned over."""
    values = dset.motors[axis]
    return 0.5 * (float(values.min()) + float(values.max()))


def strain_reference(dset, axis, reference="centre"):
    """The position of the 2theta motor that is taken as zero strain.

    Args:
        dset (:obj:`darling.DataSet`): The data set.
        axis (:obj:`int`): The motor dimension of the 2theta motor.
        reference: "centre" for the centre of the scanned 2theta range, "median" for the
            median over the sample, or a position of the motor.

    Returns:
        :obj:`float`: The reference position, or None for the median over the sample.
    """
    if reference == "median":
        return None
    if reference in ("centre", "center"):
        return scan_centre(dset, axis)
    return float(reference)


def delta_two_theta(com_strain_motor, mask, scale=1.0, reference=None):
    """The shift of the scattering angle from a reference position, in degrees.

    Args:
        com_strain_motor (:obj:`numpy.ndarray`): Centre of mass map of the motor, shape=(rows, columns).
        mask (:obj:`numpy.ndarray`): Pixels that hold signal, shape=(rows, columns).
        scale (:obj:`float`): Degrees of 2theta per unit of the motor.
        reference (:obj:`float`): The position of the motor that is zero strain, e.g the centre
            of the scan. Defaults to None, in which case the median over the sample is used.

    Returns:
        :obj:`numpy.ndarray`: The shift of 2theta of shape=(rows, columns), nan outside the mask.
    """
    shift = masked(com_strain_motor, mask)
    if reference is None:
        reference = np.nanmedian(shift)
    return (shift - reference) * scale


def relative_strain(delta_two_theta, two_theta):
    """Relative strain from the shift of the scattering angle.

    Differentiating Braggs law at a fixed wavelength gives

        delta 2theta = -2 * strain * tan(theta)

    Args:
        delta_two_theta (:obj:`numpy.ndarray`): Shift of 2theta in degrees, shape=(rows, columns).
        two_theta (:obj:`float`): The scattering angle of the reflection in degrees.

    Returns:
        :obj:`numpy.ndarray`: The relative strain map of shape=(rows, columns).
    """
    theta = np.radians(two_theta / 2.0)
    return -np.radians(delta_two_theta) / (2.0 * np.tan(theta))


def bragg_two_theta(dset, unit_cell, hkl, energy=None):
    """The scattering angle 2theta of a reflection from Braggs law.

    Args:
        dset (:obj:`darling.DataSet`): The data set, the energy is read from its scan parameters.
        unit_cell (:obj:`list` of :obj:`float`): [a, b, c, alpha, beta, gamma] in Angstrom and degrees.
        hkl (:obj:`tuple` of :obj:`int`): The Miller indices of the reflection.
        energy (:obj:`float`): The x-ray energy in keV. Defaults to None, in which case the
            energy stored in the scan file is used.

    Returns:
        :obj:`float`: 2theta in degrees.
    """
    if energy is None:
        energy = dset.scan_params["invariant_motors"].get("energy")
        if energy is None:
            raise ValueError("No energy is stored in the scan file, set ENERGY")
    wavelength = darling.diffraction.energy_to_wavelength(energy)
    spacing = darling.crystal.lattice_spacing(
        np.asarray(unit_cell, float), np.asarray(hkl)
    )
    two_theta = 2 * np.degrees(np.arcsin(wavelength / (2 * spacing)))
    log(
        f"reflection {tuple(hkl)}: d = {spacing:.5f} A, energy = {energy:.4f} keV, "
        f"theta = {two_theta / 2:.4f} deg, 2theta = {two_theta:.4f} deg"
    )
    return float(two_theta)


def strain_free_rocking_angle(
    com_rocking, delta_two_theta, mask, rocking_per_two_theta=0.5
):
    """Remove the strain from the centre of mass map of the rocking angle (theta).

    A strain moves the Bragg angle by delta theta = -strain * tan(theta) and the scattering
    angle by delta 2theta = -2 * strain * tan(theta). The rocking angle at which a pixel
    diffracts therefore holds half of its shift in 2theta on top of the rotation of its
    lattice. Subtracting that half leaves the lattice rotation alone.

    Args:
        com_rocking (:obj:`numpy.ndarray`): Centre of mass map of the rocking motor, shape=(rows, columns).
        delta_two_theta (:obj:`numpy.ndarray`): Shift of 2theta in degrees, shape=(rows, columns).
        mask (:obj:`numpy.ndarray`): Pixels that hold signal, shape=(rows, columns).
        rocking_per_two_theta (:obj:`float`): Shift of the rocking motor per degree of shift in
            2theta under strain. 0.5 from Braggs law, -0.5 when the rocking motor and the
            2theta motor turn in opposite directions.

    Returns:
        :obj:`numpy.ndarray`: The lattice rotation map in units of the rocking motor.
    """
    shift = np.where(mask & np.isfinite(delta_two_theta), delta_two_theta, 0.0)
    return com_rocking - rocking_per_two_theta * shift


def measured_slope(com_rocking, delta_two_theta, mask):
    """The slope of the rocking angle against the shift in 2theta over the pixels with signal.

    This is 0.5 (or -0.5) when the variations over the sample are all strain and 0 when they
    are all lattice rotation.
    """
    good = mask & np.isfinite(delta_two_theta) & np.isfinite(com_rocking)
    if good.sum() < 2 or np.ptp(delta_two_theta[good]) == 0:
        return float("nan")
    return float(np.polyfit(delta_two_theta[good], com_rocking[good], 1)[0])


def correct_two_theta(
    com, strain_axis, coupling_axes, mask, coupling=True, gradient=True
):
    """Remove the coupling to other motors and the gradient over the detector from the
    centre of mass map of the motor that measures the scattering angle (2theta).

    The centre of mass of 2theta is modelled over the pixels that hold signal as

        com_2theta = offset
                     + coupling * (com_motor - median(com_motor))    for each coupled motor
                     + gradient_row * (row - mean(row)) + gradient_column * (column - mean(column))

    and the coupling and gradient terms are subtracted. The terms are fitted together, since
    the centre of mass of the coupled motor may itself have a gradient over the detector. The
    fit is a least squares fit that is repeated without the pixels that are further than three
    standard deviations from the model.

    NOTE: the fit can not tell an instrumental coupling or gradient from a real one. A real
    strain gradient over the field of view, or a strain that truly follows the lattice rotation,
    is removed as well. To avoid this, fit the terms on a reference scan (e.g an undeformed
    crystal) and pass the fitted values as numbers for the other scans.

    Args:
        com (:obj:`numpy.ndarray`): Centre of mass maps of shape=(rows, columns, ndim).
        strain_axis (:obj:`int`): The motor dimension of the motor that measures 2theta.
        coupling_axes (:obj:`list` of :obj:`int`): The motor dimensions that 2theta couples to.
        mask (:obj:`numpy.ndarray`): Pixels that hold signal, shape=(rows, columns).
        coupling (:obj:`bool`, :obj:`float` or :obj:`list` of :obj:`float`): True fits the
            coupling, False leaves it in. A number (one per coupled motor) is used as is,
            in units of the 2theta motor per unit of the coupled motor.
        gradient (:obj:`bool` or :obj:`tuple` of :obj:`float`): True fits the gradient, False
            leaves it in. A tuple (per row, per column) is used as is, in units of the 2theta
            motor per pixel.

    Returns:
        :obj:`numpy.ndarray`: The corrected centre of mass map of 2theta, shape=(rows, columns).
        :obj:`dict`: The coupling, gradient and offset that were used.
    """
    rows, columns = np.indices(mask.shape, dtype=np.float64)
    target = com[..., strain_axis].astype(np.float64)
    good = mask & np.isfinite(target)

    # the terms of the model, each centred on the pixels that hold signal
    coupled = []
    for axis in coupling_axes:
        values = com[..., axis].astype(np.float64)
        coupled.append(values - np.median(values[good]))
    ramp = [rows - rows[good].mean(), columns - columns[good].mean()]

    fit_coupling = coupling is True and len(coupled) > 0
    fit_gradient = gradient is True

    # the terms with given values are removed before the fit
    fixed = np.zeros(mask.shape)
    coupling_values = np.zeros(len(coupled))
    gradient_values = np.zeros(2)
    if not isinstance(coupling, bool):
        coupling_values = np.atleast_1d(np.asarray(coupling, dtype=np.float64))
        if len(coupling_values) != len(coupled):
            raise ValueError(
                f"Expected {len(coupled)} coupling value(s) but got {coupling}"
            )
        fixed += sum(c * term for c, term in zip(coupling_values, coupled))
    if not isinstance(gradient, bool):
        gradient_values = np.asarray(gradient, dtype=np.float64)
        fixed += gradient_values[0] * ramp[0] + gradient_values[1] * ramp[1]

    terms = (coupled if fit_coupling else []) + (ramp if fit_gradient else [])
    offset = float(np.median((target - fixed)[good]))
    if len(terms) > 0:
        keep = good.copy()
        for _ in range(4):
            design = np.column_stack(
                [np.ones(keep.sum())] + [term[keep] for term in terms]
            )
            solution = np.linalg.lstsq(design, (target - fixed)[keep], rcond=None)[0]
            model = solution[0] + sum(c * term for c, term in zip(solution[1:], terms))
            residual = target - fixed - model
            keep = good & (np.abs(residual) < 3 * np.std(residual[keep]))
        offset = float(solution[0])
        fitted = list(solution[1:])
        if fit_coupling:
            coupling_values = np.array(fitted[: len(coupled)])
            fitted = fitted[len(coupled) :]
        if fit_gradient:
            gradient_values = np.array(fitted)

    correction = sum(c * term for c, term in zip(coupling_values, coupled))
    correction = (
        correction + gradient_values[0] * ramp[0] + gradient_values[1] * ramp[1]
    )
    coefficients = dict(
        coupling=[float(c) for c in coupling_values],
        gradient=[float(g) for g in gradient_values],
        offset=offset,
    )
    return target - correction, coefficients


def strain_axis(dset, strain_motor="obrx"):
    """The motor dimension of the motor that measures the scattering angle.

    Args:
        dset (:obj:`darling.DataSet`): The data set.
        strain_motor (:obj:`str`): Short name or h5 path of the motor. Defaults to "obrx",
            the 2theta of the objective. With "auto" this is the scanned motor that is not
            a motor of the sample stage.

    Returns:
        :obj:`int`: The index of the motor among the scanned motors.
    """
    names = dset.scan_params["motor_names"]
    if strain_motor == "auto":
        other = [i for i, name in enumerate(names) if not name.startswith(SAMPLE_STAGE)]
        if len(other) != 1:
            raise ValueError(
                f"Could not tell which of the scanned motors {names} measures the "
                f"scattering angle, set STRAIN_MOTOR to select it"
            )
        return other[0]
    return motor_axis(dset, strain_motor)


def motor_axis(dset, motor):
    """The motor dimension of a scanned motor, given by its short name or h5 path."""
    names = dset.scan_params["motor_names"]
    path = dset.reader.config.motor_path(motor)
    if path not in names:
        config = dset.reader.config
        message = f"The motor {motor} is not one of the scanned motors {names}."
        for leader, followers in dset.scan_params.get("coupled_motors", {}).items():
            if path in followers:
                message += f" It moves together with {leader}."
        short = {p: n for n, p in config.motor_map.items()}.get(path, motor)
        if config.readbacks is not None and short in config.readbacks:
            moved = float(np.ptp(config.readbacks[short]))
            tolerance = config.motor_tolerances.get(short, config.motor_tolerance)
            message += (
                f" Its readback moves by {moved:.3g} over the scan, a motor is taken as "
                f"scanned when it moves by more than {tolerance:.3g}."
            )
        else:
            message += " No readback of it was found in the scan files."
        raise ValueError(message)
    return names.index(path)


def output_name(data_dir, scan_id):
    """The base name of the result files of a scan, <sample>_<scan id> or the file name pattern."""
    sample = os.path.basename(os.path.normpath(data_dir))
    scan = str(scan_id).replace(",", "_").replace(" ", "")
    if any(c.isalpha() for c in scan) and scan != "all":
        # the scan is given by the names of its files, which already hold the sample name
        name = scan
    else:
        name = f"{sample}_{scan}"
    # patterns for the folder or file names are reduced to the part that is spelled out
    for character in "*?[]":
        name = name.replace(character, "")
    return name.strip("_")


def check_output(out_dir, name, overwrite):
    """Stop before any work is done if the results exist and are not to be overwritten."""
    for ending in (".dar5", "_maps.h5"):
        path = os.path.join(out_dir, name + ending)
        if os.path.exists(path) and not overwrite:
            raise FileExistsError(
                f"{path} already exists, set OVERWRITE = True to replace it"
            )


def save(dset, maps, settings, out_dir, name, overwrite):
    """Save the cleaned data as .dar5 and the maps as .h5.

    The .dar5 file is loaded back with ``darling.DataSet("<name>.dar5")``.

    Args:
        dset (:obj:`darling.DataSet`): The cleaned data set.
        maps (:obj:`dict`): The maps to save, see analyse().
        settings (:obj:`dict`): The parameters that the script was run with.
        out_dir (:obj:`str`): Folder to write to.
        name (:obj:`str`): Base name of the files.
        overwrite (:obj:`bool`): Replace files that already exist.
    """
    check_output(out_dir, name, overwrite)
    os.makedirs(out_dir, exist_ok=True)
    dar5 = os.path.join(out_dir, name + ".dar5")
    maps_file = os.path.join(out_dir, name + "_maps.h5")
    for path in (dar5, maps_file):
        if os.path.exists(path):
            os.remove(path)

    dset.save(dar5)
    log(f"saved {dar5}")

    scan_params = dset._to_jsonable(dset.scan_params)
    with h5py.File(maps_file, "w") as f:
        for key, value in maps.items():
            if value is None:
                continue
            if key.endswith("_parameters") or key.endswith("_names"):
                f.attrs[key] = json.dumps(value)
            else:
                f.create_dataset(key, data=value)
        f.create_dataset("motors", data=dset.motors)
        f.attrs["motor_names"] = json.dumps(scan_params["motor_names"])
        f.attrs["scan_params"] = json.dumps(scan_params)
        f.attrs["settings"] = json.dumps(settings)
        f.attrs["darling-version"] = darling.__version__
    log(f"saved {maps_file}")


def figure(panels, path, suptitle=None):
    """Write a row of maps to a png file.

    Args:
        panels (:obj:`list` of :obj:`dict`): One dict per panel with the keys "image" and
            "title" and optionally "cmap", "label" (of the colour bar), "symmetric" (colour
            scale centred on zero, or on the value of "centre") and "colorkey" (rgb colour
            key to inset, for rgb images).
        path (:obj:`str`): The png file to write.
        suptitle (:obj:`str`): Title of the figure.
    """
    fig, axes = plt.subplots(
        1, len(panels), figsize=(5.2 * len(panels), 4.6), squeeze=False
    )
    for ax, panel in zip(axes[0], panels):
        image = panel["image"]
        if image.ndim == 3:
            ax.imshow(image, interpolation="nearest")
            if panel.get("colorkey") is not None:
                inset = ax.inset_axes([0.76, 0.76, 0.22, 0.22])
                inset.imshow(panel["colorkey"], origin="lower")
                inset.set_xticks([])
                inset.set_yticks([])
        else:
            finite = image[np.isfinite(image)]
            if finite.size:
                vmin, vmax = np.percentile(finite, [1, 99])
            else:
                vmin, vmax = None, None
            if panel.get("symmetric") and finite.size:
                # a diverging colour scale that is centred on zero, or on the given value
                centre = panel.get("centre", 0.0)
                half = max(abs(vmin - centre), abs(vmax - centre))
                vmin, vmax = centre - half, centre + half
            im = ax.imshow(
                image,
                cmap=panel.get("cmap", "viridis"),
                vmin=vmin,
                vmax=vmax,
                interpolation="nearest",
            )
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label=panel.get("label"))
        ax.set_title(panel["title"])
        ax.set_xlabel("detector column")
        ax.set_ylabel("detector row")
    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log(f"saved {path}")


def scan_intensity(dset, mask=None):
    """The intensity summed over the detector at each position of the scan.

    Args:
        dset (:obj:`darling.DataSet`): The (background subtracted) data set.
        mask (:obj:`numpy.ndarray`): Pixels to sum over, shape=(rows, columns). None sums
            over all pixels.

    Returns:
        :obj:`numpy.ndarray`: The summed intensity of shape=scan_shape.
    """
    total = np.zeros(dset.data.shape[2:], dtype=np.float64)
    # row by row, to not make a copy of the data
    for row in range(dset.data.shape[0]):
        pixels = dset.data[row] if mask is None else dset.data[row][mask[row]]
        total += pixels.sum(axis=0, dtype=np.float64)
    return total


def scan_figure(dset, intensity, path, suptitle=None):
    """Write the intensity over the scanned motors to a png file.

    A 1D scan is drawn as a curve and a 2D scan as a heat map over the two motors. A 3D
    scan is drawn as three heat maps, each summed over one of the motors.

    Args:
        dset (:obj:`darling.DataSet`): The data set.
        intensity (:obj:`numpy.ndarray`): Summed intensity of shape=scan_shape, see
            scan_intensity().
        path (:obj:`str`): The png file to write.
        suptitle (:obj:`str`): Title of the figure.
    """
    ndim = intensity.ndim
    labels = [motor_label(dset, axis) for axis in range(ndim)]
    # the positions of each motor along its own dimension
    positions = [
        np.moveaxis(dset.motors[axis], axis, 0).reshape(intensity.shape[axis], -1)[:, 0]
        for axis in range(ndim)
    ]

    if ndim == 1:
        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        ax.plot(positions[0], intensity, "o-", color="tab:blue", markersize=4)
        ax.set_xlabel(labels[0])
        ax.set_ylabel("summed intensity (counts)")
        ax.grid(alpha=0.3)
    else:
        pairs = [(0, 1)] if ndim == 2 else [(0, 1), (0, 2), (1, 2)]
        fig, axes = plt.subplots(
            1, len(pairs), figsize=(5.6 * len(pairs), 4.6), squeeze=False
        )
        for ax, (a, b) in zip(axes[0], pairs):
            other = tuple(axis for axis in range(ndim) if axis not in (a, b))
            image = intensity.sum(axis=other) if other else intensity
            im = ax.pcolormesh(
                positions[a], positions[b], image.T, cmap="magma", shading="nearest"
            )
            ax.set_xlabel(labels[a])
            ax.set_ylabel(labels[b])
            ax.ticklabel_format(useOffset=False)
            if other:
                ax.set_title(f"summed over {labels[other[0]]}")
            fig.colorbar(
                im, ax=ax, fraction=0.046, pad=0.03, label="summed intensity (counts)"
            )
    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log(f"saved {path}")


def motor_label(dset, axis):
    """The short name of a scanned motor, e.g samRx."""
    path = dset.scan_params["motor_names"][axis]
    short_names = {p: name for name, p in dset.reader.config.motor_map.items()}
    return short_names.get(path, os.path.basename(path))


# =============================================================================================
# Signal above the noise in the frames of a scan, see frame_signal.py
# =============================================================================================


def _robust_sigma(values):
    """The spread of values that is not changed by a few outliers (scaled median deviation)."""
    sigma = 1.4826 * np.median(np.abs(values - np.median(values)))
    return sigma if sigma > 0 else np.std(values)


def _deviation(values):
    """Values minus their median, in units of their scatter (not changed by a few outliers)."""
    values = np.asarray(values, dtype=np.float64)
    sigma = _robust_sigma(values[np.isfinite(values)])
    return np.nan_to_num(
        (values - np.nanmedian(values)) / (sigma if sigma > 0 else 1.0)
    )


def smoothed_frames(
    dset, mode="auto", roi=None, binning=4, smooth=30.0, median=3, stripes=True
):
    """The frames of a scan with the noise of the single pixels taken away.

    The data set must hold the data as it was loaded, without the background removed. Each
    frame has the mean dark frame subtracted, single hot readouts are removed with a median
    filter, the offset of each detector row is removed (the rows of the gh2 camera shift
    up and down together from frame to frame, which gives stripes that are much stronger
    than a weak signal), and the frame is binned and then smoothed with a Gaussian.

    Args:
        dset (:obj:`darling.DataSet`): The data set as loaded, see load().
        mode (:obj:`str`): "dark" subtracts the mean of the dark frames of the scan, "none"
            subtracts nothing, "auto" is "dark" when the scan has dark frames.
        roi (:obj:`tuple` of :obj:`int`): The detector roi that the data was loaded with.
        binning (:obj:`int`): The frames are binned by this many pixels in each direction.
        smooth (:obj:`float`): The sigma of the Gaussian in detector pixels, 0 for none.
        median (:obj:`int`): The size of the median filter in detector pixels, 0 for none.
        stripes (:obj:`bool`): Subtract the median of each detector row from the row.

    Returns:
        :obj:`numpy.ndarray`: The frames of shape=(frames, rows // binning, columns // binning)
            in counts per detector pixel.
    """
    reader, scan_id = dset.reader, dset.scan_params["scan_id"]
    data = dset.data.reshape(*dset.data.shape[:2], -1)
    frames = data.shape[2]
    rows, columns = data.shape[0] // binning, data.shape[1] // binning

    dark = 0.0
    if mode in ("auto", "dark") and len(reader.config.get_dark_files(scan_id)) > 0:
        dark = reader.dark(scan_id, roi=roi) * dset.scan_params.get(
            "frames_per_position", 1
        )
        log("background: subtracted the mean of the dark frames")
    elif mode == "dark":
        raise FileNotFoundError(
            f"BACKGROUND = 'dark' but scan {scan_id} has no dark files"
        )
    else:
        log("background: no dark frames are subtracted")

    stack = np.empty((frames, rows, columns), dtype=np.float32)
    log(
        f"smoothing {frames} frames to {rows} x {columns} pixels, {stack.nbytes / 1e9:.2f} GB"
    )
    for i in range(frames):
        frame = data[..., i].astype(np.float32) - dark
        if median and median > 1:
            frame = median_filter(frame, size=median)
        if stripes:
            frame -= np.median(frame, axis=1, keepdims=True)
        frame = frame[: rows * binning, : columns * binning]
        frame = frame.reshape(rows, binning, columns, binning).mean(axis=(1, 3))
        if smooth and smooth > 0:
            frame = gaussian_filter(frame, smooth / binning)
        stack[i] = frame
        if (i + 1) % 50 == 0:
            log(f"smoothed {i + 1} of the {frames} frames")
    return stack


def frame_signal(
    stack,
    width=1,
    scale_static=True,
    components=0,
    detection=5.0,
    false_alarm=0.01,
    level=3.0,
):
    """Search the smoothed frames of a scan for a weak signal, see frame_signal.py.

    Two things are made from the frames. The first is the track: the place of the maximum
    of each smoothed frame as it is. The second is the significance of each frame: the part
    that is the same in all the frames (the median frame, scaled to each frame) is
    subtracted and what is left is divided by the noise of each pixel, which is measured as
    the scatter of the pixel over the scan. A number of metrics of this significance image
    are made for each frame.

    Args:
        stack (:obj:`numpy.ndarray`): The smoothed frames, see smoothed_frames(). It is
            changed in place to the significance of each frame.
        width (:obj:`int`): The number of neighbouring frames that are averaged.
        scale_static (:obj:`bool`): Fit the amplitude and the offset of the static part to
            each frame (for a beam that changes in intensity), else subtract it as it is.
        components (:obj:`int`): The number of principal components of the frames to remove
            after the static part, for patterns that come and go over the scan.
        detection (:obj:`float`): A frame stands out in a metric when it is this many times
            the scatter between the frames away from the median frame.
        false_alarm (:obj:`float`): The probability that a scan of noise gives a signal in
            the metrics that have a threshold from the statistics of noise.
        level (:obj:`float`): The significance above which a pixel counts as bright.

    Returns:
        :obj:`dict`: With

            - metrics: a list with one dict for each metric with the keys name, group, unit, values
              (one for each frame), deviation (values minus their median over the scan in
              units of their scatter), found (the frames that stand out) and two_sided.
            - track_row, track_column: the place of the maximum of each smoothed frame.
            - usual_row, usual_column: the median of the track.
            - row, column: the place of the most significant pixel of each frame.
            - area_row, area_column: the centre of the largest connected area of each frame.
            - peak: the significance of that pixel, and threshold for it.
            - static: the median frame, amplitude: its amplitude in each frame.
            - highest: the highest significance of each pixel over the scan.
            - along_rows, along_columns: the highest significance over the columns (rows)
              for each frame, shape=(frames, rows) and (frames, columns).
            - strongest: the index of the frame with the highest peak, strongest_frame: its
              significance image.

            All places are in pixels of the binned frames.
    """
    frames, rows, columns = stack.shape
    flat = stack.reshape(frames, -1)

    # the track: where the maximum of each smoothed frame is
    track = np.argmax(flat, axis=1)
    track_row, track_column = np.unravel_index(track, (rows, columns))
    usual_row, usual_column = np.median(track_row), np.median(track_column)

    # subtract what is the same in all the frames
    static = np.median(stack, axis=0)
    amplitude = np.ones(frames)
    template = static.ravel() - static.mean()
    norm = max(float(template @ template), 1e-30)
    for i in range(frames):
        if scale_static:
            amplitude[i] = float(template @ flat[i]) / norm
        flat[i] -= amplitude[i] * static.ravel()
        flat[i] -= flat[i].mean()
    if components:
        # the patterns that explain most of what changes between the frames
        u, singular, vt = np.linalg.svd(flat, full_matrices=False)
        flat -= (u[:, :components] * singular[:components]) @ vt[:components]
    if width > 1:
        # the first and the last frames have fewer neighbours, these are scaled such that
        # the noise is the same in all the frames
        stack[:] = uniform_filter1d(stack, width, axis=0, mode="constant")
        share = uniform_filter1d(np.ones(frames), width, mode="constant")
        stack /= np.sqrt(share)[:, None, None].astype(np.float32)

    # in units of the noise of each pixel, which is its scatter over the scan. A scan has
    # too few frames to know the noise of one pixel well, so it is averaged over the pixels
    # around it.
    centre = np.median(stack, axis=0)
    sigma = 1.4826 * np.median(np.abs(stack - centre), axis=0)
    sigma = np.sqrt(gaussian_filter(sigma.astype(np.float64) ** 2, 10)).astype(
        np.float32
    )
    sigma = np.maximum(sigma, max(0.1 * np.median(sigma), 1e-12))
    stack -= centre
    stack /= sigma

    names = [
        "most significant pixel",
        f"area above {level:g} sigma",
        f"largest connected area above {level:g} sigma",
        "intensity of the largest connected area",
        "spread of the frame",
        "skewness of the frame",
        "gradient of the frame",
        "correlation with the frame before",
    ]
    values = {name: np.full(frames, np.nan) for name in names}
    place = np.argmax(flat, axis=1)
    row, column = np.unravel_index(place, (rows, columns))
    # the centre of the largest connected area of each frame
    area_row, area_column = np.full(frames, np.nan), np.full(frames, np.nan)
    for i in range(frames):
        z = stack[i]
        bright = z > level
        values[names[0]][i] = z[row[i], column[i]]
        values[names[1]][i] = np.count_nonzero(bright)
        regions, number = label(bright)
        values[names[2]][i] = values[names[3]][i] = 0
        if number:
            sizes = np.bincount(regions.ravel())[1:]
            largest = regions == np.argmax(sizes) + 1
            values[names[2]][i] = sizes.max()
            values[names[3]][i] = z[largest].sum(dtype=np.float64)
            area_row[i], area_column[i] = center_of_mass(z, largest)
        spread = z.std(dtype=np.float64)
        values[names[4]][i] = spread
        values[names[5]][i] = np.mean((z - z.mean()) ** 3, dtype=np.float64) / spread**3
        gradient_rows, gradient_columns = np.gradient(z)
        values[names[6]][i] = np.sqrt(np.mean(gradient_rows**2 + gradient_columns**2))
        if i >= width:
            # the last frame that shares no frame with this one
            values[names[7]][i] = np.corrcoef(flat[i], flat[i - width])[0, 1]

    # the highest pixel of a frame of noise follows an extreme value (Gumbel) distribution,
    # from the median and the median deviation of the frames: median = location - scale *
    # log(log(2)) and median deviation = 0.767 * scale.
    peak = values[names[0]]
    scale = max(np.median(np.abs(peak - np.median(peak))) / 0.767, 0.05)
    location = np.median(peak) + scale * np.log(np.log(2))
    threshold = location - scale * np.log(-np.log1p(-false_alarm) / frames)

    def metric(name, unit, numbers, group, found=None, two_sided=False, low=False):
        """One metric over the frames of a scan, with the frames in which it stands out."""
        deviation = _deviation(numbers)
        if found is None:
            signed = (
                np.abs(deviation) if two_sided else (-deviation if low else deviation)
            )
            found = signed > detection
        return {
            "name": name,
            "group": group,
            "unit": unit,
            "values": np.asarray(numbers, dtype=np.float64),
            "deviation": deviation,
            "found": found,
            "two_sided": two_sided,
            "low": low,
        }

    # how far the maximum of the smoothed frame is from where it usually is
    distance = np.hypot(track_row - usual_row, track_column - usual_column)
    # how far the most significant pixel moves to the frame before or after: in noise it is
    # anywhere in the frame, a signal that stays keeps it in place. The chance that noise
    # puts it within this distance, in any of the frames of the scan.
    step = np.hypot(np.diff(row), np.diff(column))
    nearest = np.minimum(np.r_[step, np.inf], np.r_[np.inf, step])
    chance = np.minimum(np.pi * np.maximum(nearest, 1.0) ** 2 / (rows * columns), 1.0)

    # metrics of one group measure the same thing in different ways
    metrics = [
        metric(
            "distance of the maximum from its usual place", "pixels", distance, "place"
        ),
        metric("row of the maximum", "pixels", track_row, "place", two_sided=True),
        metric(
            "column of the maximum", "pixels", track_column, "place", two_sided=True
        ),
        metric(names[0], "sigma", peak, "pixel", found=peak > threshold),
        metric(
            "distance of the most significant pixel to the next frame",
            "pixels",
            nearest,
            "stays",
            found=chance * 2 * frames < false_alarm,
            low=True,
        ),
        metric(names[1], "pixels", values[names[1]], "area"),
        metric(names[2], "pixels", values[names[2]], "area"),
        metric(names[3], "sigma", values[names[3]], "area"),
        metric(names[4], "sigma", values[names[4]], "distribution"),
        metric(names[5], "", values[names[5]], "distribution"),
        metric(names[6], "sigma per pixel", values[names[6]], "distribution"),
        metric(names[7], "", values[names[7]], "correlation"),
        metric("amplitude of the static part", "", amplitude, "beam", two_sided=True),
    ]
    metrics[3]["threshold"] = float(threshold)
    # the amplitude of the static part is the intensity of the beam, not a signal
    metrics[-1]["found"] = np.zeros(frames, dtype=bool)

    strongest = int(np.argmax(peak))
    return {
        "metrics": metrics,
        "track_row": track_row,
        "track_column": track_column,
        "usual_row": float(usual_row),
        "usual_column": float(usual_column),
        "row": row,
        "column": column,
        "area_row": area_row,
        "area_column": area_column,
        "peak": peak,
        "threshold": float(threshold),
        "static": static,
        "amplitude": amplitude,
        "highest": stack.max(axis=0),
        "along_rows": stack.max(axis=2),
        "along_columns": stack.max(axis=1),
        "strongest": strongest,
        "strongest_frame": stack[strongest].copy(),
    }


def signal_figure(x, xlabel, signal, found, extent, path, suptitle=None):
    """Write the search for signal in the frames of a scan to a png file, see frame_signal().

    Args:
        x (:obj:`numpy.ndarray`): The motor position (or the number) of each frame.
        xlabel (:obj:`str`): The label of x.
        signal (:obj:`dict`): The output of frame_signal(), with the places in detector
            pixels.
        found (:obj:`numpy.ndarray`): True for the frames to mark in the track.
        extent (:obj:`tuple`): The detector columns and rows that the images cover,
            (column_min, column_max, row_max, row_min).
        path (:obj:`str`): The png file to write.
        suptitle (:obj:`str`): Title of the figure.
    """
    fig, axes = plt.subplots(3, 2, figsize=(13, 13))
    best = signal["strongest"]

    # the track of the maximum of the smoothed frames
    for ax, key, usual, name in [
        (axes[0, 0], "track_row", "usual_row", "row"),
        (axes[0, 1], "track_column", "usual_column", "column"),
    ]:
        ax.axhline(signal[usual], color="0.6", linewidth=0.8)
        ax.plot(x, signal[key], "o-", color="tab:blue", markersize=3, linewidth=0.8)
        ax.plot(x[found], signal[key][found], "o", color="tab:red", markersize=6)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(f"detector {name}")
        ax.set_title(f"{name} of the maximum of each smoothed frame")
        ax.ticklabel_format(axis="x", useOffset=False)

    # the significance over the scan and over one direction of the detector
    step = (x[-1] - x[0]) / max(len(x) - 1, 1) or 1.0
    for ax, key, name, limits in [
        (axes[1, 0], "along_rows", "row", (extent[3], extent[2])),
        (axes[1, 1], "along_columns", "column", (extent[0], extent[1])),
    ]:
        image = signal[key].T
        im = ax.imshow(
            image,
            cmap="magma",
            vmin=2,
            vmax=max(np.percentile(image, 99.9), 5),
            aspect="auto",
            origin="lower",
            extent=(x[0] - step / 2, x[-1] + step / 2, *limits),
            interpolation="nearest",
        )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="sigma")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(f"detector {name}")
        other = "columns" if name == "row" else "rows"
        ax.set_title(f"highest significance over the {other}, static part removed")
        ax.ticklabel_format(axis="x", useOffset=False)

    spot = (signal["column"][best], signal["row"][best])
    images = [
        (axes[2, 0], signal["highest"], "highest significance of all the frames", None),
        (axes[2, 1], signal["strongest_frame"], f"{xlabel} = {x[best]:.6g}", spot),
    ]
    for ax, image, title, mark in images:
        im = ax.imshow(
            image,
            cmap="magma",
            vmin=0,
            vmax=max(np.max(image), 5),
            extent=extent,
            interpolation="nearest",
        )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="sigma")
        if mark is not None:
            ax.plot(*mark, "o", markersize=18, mfc="none", color="cyan")
        ax.set_title(title)
        ax.set_xlabel("detector column")
        ax.set_ylabel("detector row")
    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log(f"saved {path}")


def frames_figure(x, xlabel, stack, strongest, extent, path, suptitle=None, panels=12):
    """Write the significance images of the frames around the strongest frame to a png file.

    Args:
        x (:obj:`numpy.ndarray`): The motor position (or the number) of each frame.
        xlabel (:obj:`str`): The label of x.
        stack (:obj:`numpy.ndarray`): The significance of each frame, see frame_signal().
        strongest (:obj:`int`): The index of the frame to centre on.
        extent (:obj:`tuple`): The detector columns and rows that the images cover.
        path (:obj:`str`): The png file to write.
        suptitle (:obj:`str`): Title of the figure.
        panels (:obj:`int`): The number of frames to draw.
    """
    first = int(np.clip(strongest - panels // 2, 0, max(len(stack) - panels, 0)))
    frames = range(first, min(first + panels, len(stack)))
    columns = min(4, len(frames))
    rows = int(np.ceil(len(frames) / columns))
    fig, axes = plt.subplots(
        rows, columns, figsize=(4.6 * columns, 3.7 * rows), squeeze=False
    )
    for ax in axes.ravel():
        ax.set_visible(False)
    for ax, i in zip(axes.ravel(), frames):
        ax.set_visible(True)
        im = ax.imshow(
            stack[i],
            cmap="magma",
            vmin=-2,
            vmax=8,
            extent=extent,
            interpolation="nearest",
        )
        ax.set_title(f"{xlabel} = {x[i]:.6g}", fontsize=10)
        ax.tick_params(labelsize=7)
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label="sigma")
    if suptitle:
        fig.suptitle(suptitle)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    log(f"saved {path}")


def metrics_figure(x, xlabel, metrics, detection, path, suptitle=None):
    """Write all the metrics of the frames of a scan to a png file, see frame_signal().

    One panel for each metric, with the frames that stand out marked in red, and a last
    panel with the number of metrics that each frame stands out in.

    Args:
        x (:obj:`numpy.ndarray`): The motor position (or the number) of each frame.
        xlabel (:obj:`str`): The label of x.
        metrics (:obj:`list` of :obj:`dict`): The metrics of frame_signal().
        detection (:obj:`float`): The deviation above which a frame stands out.
        path (:obj:`str`): The png file to write.
        suptitle (:obj:`str`): Title of the figure.
    """
    columns = 3
    rows = int(np.ceil((len(metrics) + 1) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(15, 2.7 * rows), squeeze=False)
    axes = axes.ravel()
    for ax, metric in zip(axes, metrics):
        values, found = metric["values"], metric["found"]
        finite = values[np.isfinite(values)]
        median, sigma = np.median(finite), _robust_sigma(finite)
        if "threshold" in metric:
            ax.axhline(metric["threshold"], color="0.4", linestyle="--", linewidth=1)
        elif not metric["low"]:
            low = median - detection * sigma if metric["two_sided"] else median
            ax.axhspan(low, median + detection * sigma, color="0.9")
        ax.axhline(median, color="0.6", linewidth=0.8)
        ax.plot(x, values, "o-", color="tab:blue", markersize=2.5, linewidth=0.8)
        ax.plot(x[found], values[found], "o", color="tab:red", markersize=5)
        unit = f" ({metric['unit']})" if metric["unit"] else ""
        ax.set_title(metric["name"] + unit, fontsize=9)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.ticklabel_format(axis="x", useOffset=False)
    ax = axes[len(metrics)]
    count = np.sum([metric["found"] for metric in metrics], axis=0)
    ax.bar(x, count, width=np.ptp(x) / len(x), color="tab:red")
    ax.set_title("number of metrics that the frame stands out in", fontsize=9)
    ax.set_xlabel(xlabel, fontsize=8)
    for ax in axes[len(metrics) + 1 :]:
        ax.set_visible(False)
    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log(f"saved {path}")


# =============================================================================================
# Maps of a scan with a weak signal, see weak_rocking.py
# =============================================================================================


def weak_signal(stack, width=1):
    """What changes over the scan in the smoothed frames, in counts and in units of the noise.

    The median of each pixel over the scan is its background (so the signal must be there in
    less than half of the frames), and the scatter of the pixel over the scan is its noise.

    Args:
        stack (:obj:`numpy.ndarray`): The smoothed frames, see smoothed_frames(). It is
            changed in place to the frames without the background, in counts.
        width (:obj:`int`): The number of neighbouring frames that are averaged.

    Returns:
        :obj:`tuple` of :obj:`numpy.ndarray`: The frames without the background (the same
            array as stack), the noise of each pixel of shape=(rows, columns) and the
            background of each pixel.
    """
    frames = len(stack)
    background = np.median(stack, axis=0)
    stack -= background
    # an offset that is left in a frame (the beam or the detector drifts)
    stack -= np.median(stack.reshape(frames, -1), axis=1)[:, None, None]
    if width > 1:
        # the first and the last frames have fewer neighbours to average with
        stack[:] = uniform_filter1d(stack, width, axis=0, mode="constant")
        stack /= uniform_filter1d(np.ones(frames), width, mode="constant")[
            :, None, None
        ]
    # a scan has too few frames to know the noise of one pixel well, so it is averaged over
    # the pixels around it.
    sigma = 1.4826 * np.median(np.abs(stack - np.median(stack, axis=0)), axis=0)
    sigma = np.sqrt(gaussian_filter(sigma.astype(np.float64) ** 2, 10)).astype(
        np.float32
    )
    sigma = np.maximum(sigma, max(0.1 * np.median(sigma), 1e-12))
    return stack, sigma, background


def weak_maps(residual, sigma, positions, snr=3.0, min_size=0):
    """The maps of a 1D scan with a weak signal: intensity, centre and width of each pixel.

    Only the parts of the scan that are above the noise and that hang together are used: a
    readout (a pixel in a frame) counts when it is more than snr times the noise above the
    background, and when it is part of a connected group of such readouts (connected over
    the detector and over neighbouring frames) of at least min_size readouts. Noise also
    gives readouts above the threshold, but in small groups.

    Args:
        residual (:obj:`numpy.ndarray`): The frames without the background, of
            shape=(frames, rows, columns), see weak_signal().
        sigma (:obj:`numpy.ndarray`): The noise of each pixel, shape=(rows, columns).
        positions (:obj:`numpy.ndarray`): The motor position of each frame.
        snr (:obj:`float`): The threshold in units of the noise.
        min_size (:obj:`int`): The smallest connected group of readouts that is kept.

    Returns:
        :obj:`dict`: The maps of shape=(rows, columns): mask (True where there is signal),
            intensity (summed over the scan, counts), com (centre of mass position of the
            motor), fwhm (from the second moment), peak (the motor position of the highest
            readout) and significance (the highest readout in units of the noise). Also
            kept, the readouts that are used, of shape=(frames, rows, columns), and
            group_sizes, the sizes of all the connected groups.
    """
    positions = np.asarray(positions, dtype=np.float64)
    above = residual > snr * sigma
    groups, number = label(above)
    sizes = np.bincount(groups.ravel())[1:] if number else np.zeros(0, dtype=int)
    large = np.flatnonzero(sizes >= min_size) + 1
    kept = np.isin(groups, large)

    weights = np.where(kept, residual, 0).astype(np.float64)
    intensity = weights.sum(axis=0)
    mask = intensity > 0
    safe = np.where(mask, intensity, 1.0)
    shape = (-1, 1, 1)
    com = (weights * positions.reshape(shape)).sum(axis=0) / safe
    variance = (weights * (positions.reshape(shape) - com) ** 2).sum(axis=0) / safe
    highest = np.argmax(weights, axis=0)
    significance = np.take_along_axis(residual, highest[None], axis=0)[0] / sigma
    maps = {
        "mask": mask,
        "intensity": intensity,
        "com": np.where(mask, com, np.nan),
        "fwhm": np.where(mask, FWHM * np.sqrt(variance), np.nan),
        "peak": np.where(mask, positions[highest], np.nan),
        "significance": np.where(mask, significance, np.nan),
        "kept": kept,
        "group_sizes": sizes,
    }
    return maps


def weak_curve(residual, sigma, mask, binning=1):
    """The curve of a weak signal over the scan: the frames summed over the pixels with signal.

    Args:
        residual (:obj:`numpy.ndarray`): The frames without the background, of
            shape=(frames, rows, columns), in counts per detector pixel.
        sigma (:obj:`numpy.ndarray`): The noise of each pixel, shape=(rows, columns).
        mask (:obj:`numpy.ndarray`): The pixels to sum over, shape=(rows, columns).
        binning (:obj:`int`): The binning of the frames, to give the sum in counts.

    Returns:
        :obj:`tuple` of :obj:`numpy.ndarray`: The summed intensity of each frame (counts) and
            its noise, measured from the frames themselves as the scatter of the same sum
            over the frames where the mask holds no signal.
    """
    curve = residual[:, mask].sum(axis=1, dtype=np.float64) * binning**2
    noise = _robust_sigma(curve)
    return curve, np.full(len(curve), noise)


def curve_figure(x, xlabel, curve, noise, fit, fwhm, path, suptitle=None):
    """Write the curve of the signal over the scan, with its Gaussian fit, to a png file."""
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    ax.axhline(0, color="0.6", linewidth=0.8)
    ax.errorbar(
        x, curve, yerr=noise, fmt="o", color="tab:blue", markersize=4, capsize=2
    )
    if np.isfinite(fwhm):
        ax.plot(x, fit, "-", color="tab:red", label=f"Gaussian fit, FWHM {fwhm:.4g}")
        ax.legend(frameon=False)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("intensity of the pixels with signal (counts)")
    ax.ticklabel_format(axis="x", useOffset=False)
    if suptitle:
        ax.set_title(suptitle, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log(f"saved {path}")


# =============================================================================================
# Resolution function: the mean profile of a pixel, see resolution.py
# =============================================================================================

FWHM = 2 * np.sqrt(2 * np.log(2))


def short_motor_name(path):
    """The short name of a motor from its h5 path, e.g samRx, or obrx for the objective."""
    name = os.path.basename(path)
    return "ob" + name if "/Zonda/" in path else name


def load_result(maps_file, roi=None):
    """Load the results that one of the analysis scripts saved for a scan.

    Args:
        maps_file (:obj:`str`): The <name>_maps.h5 file, <name>.dar5 is read from next to it.
        roi (:obj:`tuple` of :obj:`int`): (row_min, row_max, column_min, column_max) of the
            saved maps to use. None uses all of them.

    Returns:
        :obj:`dict`: data of shape=(rows, columns, *scan_shape), motors, the maps (intensity,
            mask, com, covariance and fit when it was made), the short motor names "labels",
            the "settings" that the scan was analysed with and "two_theta" (degrees, None
            when the scan was not analysed as a strain scan).
    """
    dar5 = maps_file[: -len("_maps.h5")] + ".dar5"
    for path in (maps_file, dar5):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} does not exist")
    window = (slice(None), slice(None))
    if roi is not None:
        window = (slice(roi[0], roi[1]), slice(roi[2], roi[3]))
    result = {}
    with h5py.File(maps_file, "r") as f:
        for key in ("intensity", "mask", "com", "covariance", "fit"):
            if key in f:
                result[key] = f[key][window]
        result["motors"] = f["motors"][()]
        result["labels"] = [
            short_motor_name(p) for p in json.loads(f.attrs["motor_names"])
        ]
        result["settings"] = json.loads(f.attrs["settings"])
        strain = json.loads(f.attrs.get("strain_correction_parameters", "{}"))
        result["two_theta"] = strain.get("two_theta")
    with h5py.File(dar5, "r") as f:
        result["data"] = f["data"][window]
    return result


def pixel_gaussians(result, centre="auto", min_intensity=0.0):
    """The centre and the covariance of the peak in each pixel.

    Args:
        result (:obj:`dict`): The results of a scan, see load_result().
        centre (:obj:`str`): "fit" takes them from the Gaussian fit, "com" from the centre of
            mass and the covariance of the intensity, "auto" from the fit when it was made.
        min_intensity (:obj:`float`): Pixels with a summed intensity below this are left out.

    Returns:
        :obj:`tuple`: centres of shape=(rows, columns, ndim), covariances of
            shape=(rows, columns, ndim, ndim), the mask of the pixels to use and the source
            ("fit" or "com").
    """
    ndim = result["motors"].shape[0]
    has_fit = "fit" in result and ndim in (1, 2)
    if centre == "fit" and not has_fit:
        raise ValueError(
            "No Gaussian fit was saved for this scan, run it again with FIT = True"
        )
    source = "fit" if (has_fit and centre in ("fit", "auto")) else "com"

    ok = result["mask"].astype(bool) & (result["intensity"] > min_intensity)
    if source == "fit" and ndim == 1:
        # amplitude, sigma, mean, background slope, background intercept, success
        fit = result["fit"]
        centres = fit[..., 2:3]
        with np.errstate(over="ignore", invalid="ignore"):
            covariances = (fit[..., 1] ** 2)[..., None, None]
        ok &= fit[..., 5] == 1
    elif source == "fit":
        # amplitude, mean_0, mean_1, sigma_0, sigma_1, rho, success
        fit = result["fit"]
        centres = fit[..., 1:3]
        s0, s1, rho = fit[..., 3], fit[..., 4], fit[..., 5]
        covariances = np.empty((*fit.shape[:2], 2, 2))
        covariances[..., 0, 0] = s0**2
        covariances[..., 1, 1] = s1**2
        covariances[..., 0, 1] = covariances[..., 1, 0] = rho * s0 * s1
        ok &= fit[..., 6] == 1
    else:
        centres, covariances = result["com"], result["covariance"]

    # leave out the pixels with a peak that is not within the scan, that is narrower (fwhm)
    # than a motor step or that is wider than the scan: these are not resolved by the scan
    variance = np.einsum("...ii->...i", covariances)
    ok &= np.isfinite(centres).all(axis=-1) & np.isfinite(covariances).all(
        axis=(-1, -2)
    )
    for axis, positions in enumerate(motor_positions(result["motors"])):
        span = positions.max() - positions.min()
        step = np.median(np.abs(np.diff(positions))) if len(positions) > 1 else 0.0
        ok &= (centres[..., axis] > positions.min()) & (
            centres[..., axis] < positions.max()
        )
        with np.errstate(invalid="ignore"):
            ok &= (variance[..., axis] > (step / FWHM) ** 2) & (
                variance[..., axis] < span**2
            )
    return centres, covariances, ok, source


def fit_quality(result, centres, covariances, ok):
    """How well a Gaussian with the fitted centre and widths describes the curve of a pixel.

    The quality is the coefficient of determination (R squared) of the measured curve against
    the Gaussian, with the height and a constant background of the Gaussian free. It is 1 for
    a curve that is a Gaussian and drops for noisy curves and for curves with several peaks.

    Args:
        result (:obj:`dict`): The results of a scan, see load_result().
        centres (:obj:`numpy.ndarray`): Centre of the peak of each pixel.
        covariances (:obj:`numpy.ndarray`): Covariance of the peak of each pixel.
        ok (:obj:`numpy.ndarray`): The pixels to compute the quality of.

    Returns:
        :obj:`numpy.ndarray`: The quality of shape=(rows, columns), nan for the other pixels.
    """
    data, motors = result["data"], result["motors"]
    ndim = motors.shape[0]
    grid = motors.reshape(ndim, -1)
    quality = np.full(ok.shape, np.nan)
    for row in range(data.shape[0]):
        use = ok[row]
        if not use.any():
            continue
        values = data[row][use].reshape(use.sum(), -1).astype(np.float64)
        offsets = grid[None, :, :] - centres[row][use][:, :, None]
        inverse = np.linalg.inv(covariances[row][use])
        distance = np.einsum("pin,pij,pjn->pn", offsets, inverse, offsets)
        model = np.exp(-0.5 * distance)
        model -= model.mean(axis=1, keepdims=True)
        values -= values.mean(axis=1, keepdims=True)
        norm = (model**2).sum(axis=1) * (values**2).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            quality[row, use] = (model * values).sum(axis=1) ** 2 / norm
    return quality


def typical_widths(covariances, ok, limit=4.0):
    """The pixels with a width along each motor that is close to the median over the pixels.

    Args:
        covariances (:obj:`numpy.ndarray`): Covariance of the peak of each pixel.
        ok (:obj:`numpy.ndarray`): The pixels to take the median over.
        limit (:obj:`float`): Largest distance from the median of the log of the width, in
            units of the scaled median absolute deviation.

    Returns:
        :obj:`numpy.ndarray`: Mask of shape=(rows, columns).
    """
    keep = ok.copy()
    with np.errstate(invalid="ignore", divide="ignore"):
        widths = 0.5 * np.log(np.einsum("...ii->...i", covariances))
    for axis in range(widths.shape[-1]):
        w = widths[..., axis]
        median = np.median(w[ok])
        spread = 1.4826 * np.median(np.abs(w[ok] - median))
        with np.errstate(invalid="ignore"):
            keep &= np.abs(w - median) <= limit * max(spread, 1e-3)
    return keep


def motor_positions(motors):
    """The positions of each scanned motor along its own dimension."""
    ndim = motors.shape[0]
    return [
        np.moveaxis(motors[axis], axis, 0).reshape(motors.shape[axis + 1], -1)[:, 0]
        for axis in range(ndim)
    ]


def _offset_bins(positions, half_range, oversampling):
    """Bin edges and centres for the offset from the centre of a peak, with a bin on zero."""
    step = np.median(np.abs(np.diff(positions))) if len(positions) > 1 else 1.0
    width = step / oversampling
    n = int(np.ceil(half_range / width))
    edges = (np.arange(-n, n + 2) - 0.5) * width
    return edges, 0.5 * (edges[1:] + edges[:-1]), step


def mean_profiles(result, centres, ok, half_ranges, weighting="equal", oversampling=4):
    """The mean of the measured curves of the pixels, each shifted to the centre of its peak.

    The curve of each pixel is normalised to a sum of one. The shifts are a fraction of a
    motor step and differ between the pixels, the mean profile is therefore sampled finer
    than the motor step.

    Args:
        result (:obj:`dict`): The results of a scan, see load_result().
        centres (:obj:`numpy.ndarray`): Centre of the peak of each pixel.
        ok (:obj:`numpy.ndarray`): The pixels to use.
        half_ranges (:obj:`list` of :obj:`float`): The profiles reach this far from the centre.
        weighting (:obj:`str`): "equal" gives each pixel the same weight, "intensity" weights
            the pixels with their summed intensity.
        oversampling (:obj:`int`): Number of bins per motor step.

    Returns:
        :obj:`dict`: "offsets" (list of the bin centres of each motor), "steps" (motor step
            sizes), "projection" (list of 1D profiles, one per motor, of the intensity
            summed over the other motors) and for 2D scans "joint" (the 2D profile) and
            "cut" (list of 1D profiles through the centre of the 2D profile). Bins that no
            pixel measured are nan.
    """
    data, motors = result["data"], result["motors"]
    ndim = motors.shape[0]
    positions = motor_positions(motors)
    bins = [_offset_bins(p, h, oversampling) for p, h in zip(positions, half_ranges)]
    sizes = [len(b[1]) for b in bins]

    sums = [np.zeros(n) for n in sizes]
    norms = [np.zeros(n) for n in sizes]
    joint_sum = np.zeros(sizes) if ndim == 2 else None
    joint_norm = np.zeros(sizes) if ndim == 2 else None

    def index(axis, centre):
        """The profile bin of each motor position for each pixel, -1 outside of the profile."""
        offset = positions[axis][None, :] - centre[:, None]
        i = np.floor(
            (offset - bins[axis][0][0]) / (bins[axis][0][1] - bins[axis][0][0])
        )
        i = i.astype(np.int64)
        i[(i < 0) | (i >= sizes[axis])] = -1
        return i

    for row in range(data.shape[0]):
        use = ok[row]
        if not use.any():
            continue
        values = data[row][use].astype(np.float64)
        total = values.reshape(len(values), -1).sum(axis=1)
        weight = total if weighting == "intensity" else np.ones(len(values))
        values *= (weight / total).reshape(-1, *[1] * ndim)
        indices = [index(axis, centres[row][use][:, axis]) for axis in range(ndim)]
        for axis in range(ndim):
            other = tuple(a + 1 for a in range(ndim) if a != axis)
            curve = values.sum(axis=other)
            inside = indices[axis] >= 0
            sums[axis] += np.bincount(indices[axis][inside], curve[inside], sizes[axis])
            w = np.broadcast_to(weight[:, None], inside.shape)
            norms[axis] += np.bincount(indices[axis][inside], w[inside], sizes[axis])
        if ndim == 2:
            inside = (indices[0][:, :, None] >= 0) & (indices[1][:, None, :] >= 0)
            flat = (indices[0][:, :, None] * sizes[1] + indices[1][:, None, :])[inside]
            n = sizes[0] * sizes[1]
            joint_sum += np.bincount(flat, values[inside], n).reshape(sizes)
            w = np.broadcast_to(weight[:, None, None], inside.shape)
            joint_norm += np.bincount(flat, w[inside], n).reshape(sizes)

    def mean(total, norm):
        """Mean of each bin. Bins that only a few pixels reach are noisy and are left as nan."""
        out = np.full(total.shape, np.nan)
        enough = norm > 0.05 * norm.max() if norm.max() > 0 else norm > 0
        out[enough] = total[enough] / norm[enough]
        return out

    profiles = dict(
        offsets=[b[1] for b in bins],
        steps=[float(b[2]) for b in bins],
        projection=[mean(s, n) for s, n in zip(sums, norms)],
    )
    if ndim == 2:
        profiles["joint"] = mean(joint_sum, joint_norm)
        # the cut through the centre: the bins within half a motor step of the centre
        cuts = []
        for axis in range(2):
            other = 1 - axis
            near = np.abs(profiles["offsets"][other]) <= 0.5 * profiles["steps"][other]
            total = np.compress(near, joint_sum, axis=other).sum(axis=other)
            norm = np.compress(near, joint_norm, axis=other).sum(axis=other)
            cuts.append(mean(total, norm))
        profiles["cut"] = cuts
    return profiles


def fitted_profile(offsets, sigmas, weights, max_pixels=50000, seed=0):
    """The mean of the Gaussians that were fitted to the pixels, each centred on zero.

    Args:
        offsets (:obj:`numpy.ndarray`): Where to evaluate the profile.
        sigmas (:obj:`numpy.ndarray`): The fitted width of each pixel.
        weights (:obj:`numpy.ndarray`): The weight of each pixel.
        max_pixels (:obj:`int`): A random selection of this many pixels is used.

    Returns:
        :obj:`numpy.ndarray`: The profile, with a maximum of one.
    """
    if len(sigmas) > max_pixels:
        keep = np.random.default_rng(seed).choice(
            len(sigmas), max_pixels, replace=False
        )
        sigmas, weights = sigmas[keep], weights[keep]
    profile = np.zeros(len(offsets))
    for start in range(0, len(sigmas), 2000):
        s = sigmas[start : start + 2000, None]
        w = weights[start : start + 2000, None]
        profile += (w * np.exp(-0.5 * (offsets[None, :] / s) ** 2) / s).sum(axis=0)
    return profile / profile.max()


def half_maximum_width(x, y):
    """The full width at half maximum of a curve, read off the curve itself (nan if not found)."""
    valid = np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(y) < 3:
        return np.nan
    peak = int(np.argmax(y))
    half = 0.5 * y[peak]
    crossings = []
    for direction in (-1, 1):
        i = peak
        while 0 <= i + direction < len(y) and y[i + direction] > half:
            i += direction
        j = i + direction
        if not 0 <= j < len(y):
            return np.nan
        crossings.append(x[i] + (x[j] - x[i]) * (y[i] - half) / (y[i] - y[j]))
    return float(crossings[1] - crossings[0])


def fit_profile(x, y):
    """Fit a Gaussian on a constant background to a 1D profile.

    Returns:
        :obj:`tuple`: The fwhm (nan when the fit fails) and the fitted curve at x.
    """
    from scipy.optimize import curve_fit

    def model(x, amplitude, mean, sigma, offset):
        """A Gaussian on a constant offset."""
        return amplitude * np.exp(-0.5 * ((x - mean) / sigma) ** 2) + offset

    valid = np.isfinite(y)
    width = half_maximum_width(x, y)
    if valid.sum() < 5 or not np.isfinite(width):
        return np.nan, np.full(len(x), np.nan)
    start = [np.nanmax(y), x[valid][np.argmax(y[valid])], width / FWHM, 0.0]
    try:
        parameters, _ = curve_fit(model, x[valid], y[valid], p0=start, maxfev=5000)
    except RuntimeError:
        return np.nan, np.full(len(x), np.nan)
    return float(FWHM * abs(parameters[2])), model(x, *parameters)


def fit_joint_profile(offsets, joint):
    """Fit a 2D Gaussian on a constant background to the 2D profile.

    Returns:
        :obj:`numpy.ndarray`: The covariance of the Gaussian, shape=(2, 2), nan when the fit
            fails.
    """
    from scipy.optimize import curve_fit

    x, y = np.meshgrid(offsets[0], offsets[1], indexing="ij")
    valid = np.isfinite(joint)

    def model(xy, amplitude, x0, y0, sx, sy, rho, offset):
        """A 2D Gaussian with correlation on a constant offset."""
        u, v = (xy[0] - x0) / sx, (xy[1] - y0) / sy
        return (
            amplitude * np.exp(-0.5 * (u**2 + v**2 - 2 * rho * u * v) / (1 - rho**2))
            + offset
        )

    # start from the moments of the profile
    w = np.where(valid, joint, 0.0)
    w = np.clip(w - 0.1 * w.max(), 0, None)
    if valid.sum() < 10 or w.sum() <= 0:
        return np.full((2, 2), np.nan)
    sx = np.sqrt((w * x**2).sum() / w.sum())
    sy = np.sqrt((w * y**2).sum() / w.sum())
    rho = np.clip((w * x * y).sum() / w.sum() / (sx * sy), -0.9, 0.9)
    start = [np.nanmax(joint), 0.0, 0.0, sx, sy, rho, 0.0]
    bounds = (
        [0, -np.inf, -np.inf, 1e-12, 1e-12, -0.999, -np.inf],
        [np.inf, np.inf, np.inf, np.inf, np.inf, 0.999, np.inf],
    )
    try:
        p, _ = curve_fit(
            model, (x[valid], y[valid]), joint[valid], p0=start, bounds=bounds
        )
    except (RuntimeError, ValueError):
        return np.full((2, 2), np.nan)
    return np.array([[p[3] ** 2, p[5] * p[3] * p[4]], [p[5] * p[3] * p[4], p[4] ** 2]])


def covariance_widths(covariance):
    """The widths (fwhm) of a 2D Gaussian with the given covariance.

    Returns:
        :obj:`dict`: "projection" is the width along each motor of the Gaussian summed over
            the other motor, "cut" the width along each motor of the cut through the centre
            (what a 1D scan of that motor sees), "principal" the widths along the long and
            the short axis of the Gaussian, "slope" the slope of the long axis (motor 0 per
            unit of motor 1) and "rho" the correlation between the two motors.
    """
    c = np.asarray(covariance, dtype=float)
    if not np.isfinite(c).all():
        nan = [np.nan, np.nan]
        return dict(projection=nan, cut=nan, principal=nan, slope=np.nan, rho=np.nan)
    sigma = np.sqrt(np.diag(c))
    rho = c[0, 1] / (sigma[0] * sigma[1])
    values, vectors = np.linalg.eigh(c)
    long_axis = vectors[:, 1]
    return dict(
        projection=[float(v) for v in FWHM * sigma],
        cut=[float(v) for v in FWHM * sigma * np.sqrt(max(1 - rho**2, 0))],
        principal=[float(v) for v in FWHM * np.sqrt(np.clip(values[::-1], 0, None))],
        slope=float(long_axis[0] / long_axis[1]) if long_axis[1] != 0 else np.inf,
        rho=float(rho),
    )


def reciprocal_covariance(
    covariance, rocking_axis, strain_axis, two_theta, per_two_theta, scale
):
    """The covariance of a rocking against 2theta scan in reciprocal space, relative to |q|.

    A shift in 2theta changes the length of q by |q| * delta 2theta / (2 tan(theta)) and
    turns it by half of the shift. The rocking angle without this turn is the direction of q
    in the crystal, across the scattering vector.

    Args:
        covariance (:obj:`numpy.ndarray`): Covariance in units of the motors, shape=(2, 2).
        rocking_axis (:obj:`int`): Motor dimension of the rocking motor.
        strain_axis (:obj:`int`): Motor dimension of the 2theta motor.
        two_theta (:obj:`float`): The scattering angle in degrees.
        per_two_theta (:obj:`float`): Shift of the rocking motor per degree of 2theta, 0.5.
        scale (:obj:`float`): Degrees of 2theta per unit of the strain motor.

    Returns:
        :obj:`numpy.ndarray`: Covariance of (q across / |q|, q along / |q|), shape=(2, 2).
            Both are without unit, q along / |q| is a strain.
    """
    transform = np.zeros((2, 2))
    transform[0, rocking_axis] = np.radians(1.0)
    transform[0, strain_axis] = -per_two_theta * np.radians(scale)
    transform[1, strain_axis] = -np.radians(scale) / (
        2 * np.tan(np.radians(two_theta / 2))
    )
    return transform @ np.asarray(covariance) @ transform.T


def resolution_figure(
    result, profiles, quality, ok, curves, ellipses, path, suptitle=None
):
    """Write the mean profiles to a png file.

    Args:
        result (:obj:`dict`): The results of a scan, see load_result().
        profiles (:obj:`dict`): The measured mean profiles, see mean_profiles().
        quality (:obj:`numpy.ndarray`): The fit quality of each pixel, see fit_quality().
        ok (:obj:`numpy.ndarray`): The pixels that were used.
        curves (:obj:`list` of :obj:`dict`): For each motor the curves to draw over the
            measured profile, label -> curve at the offsets of the motor, on the scale
            of the measured profile with a maximum of one.
        ellipses (:obj:`dict`): For 2D scans, label -> covariance to draw at half maximum.
        path (:obj:`str`): The png file to write.
        suptitle (:obj:`str`): Title of the figure.
    """
    labels = result["labels"]
    ndim = len(labels)
    joint = profiles.get("joint")
    n = ndim + (joint is not None) + 1
    fig, axes = plt.subplots(1, n, figsize=(5.6 * n, 4.6), squeeze=False)
    axes = list(axes[0])

    # the fit quality over the detector, the pixels that were not used are greyed out
    ax = axes.pop()
    im = ax.imshow(quality, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    ax.imshow(
        np.where(ok, np.nan, 1.0),
        cmap="gray",
        vmin=0,
        vmax=1.5,
        alpha=0.75,
        interpolation="nearest",
    )
    ax.set_title(f"fit quality, {ok.sum()} pixels used (others in grey)")
    ax.set_xlabel("detector column")
    ax.set_ylabel("detector row")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="R squared")

    if joint is not None:
        ax = axes.pop(0)
        x, y = profiles["offsets"]
        im = ax.pcolormesh(
            x, y, (joint / np.nanmax(joint)).T, cmap="magma", shading="nearest"
        )
        angle = np.linspace(0, 2 * np.pi, 200)
        circle = np.sqrt(2 * np.log(2)) * np.array([np.cos(angle), np.sin(angle)])
        styles = [("w", "-"), ("c", "--")]
        for (label, covariance), (colour, line) in zip(ellipses.items(), styles):
            if np.isfinite(covariance).all():
                values, vectors = np.linalg.eigh(covariance)
                points = vectors @ (np.sqrt(np.clip(values, 0, None))[:, None] * circle)
                ax.plot(points[0], points[1], color=colour, linestyle=line, label=label)
        ax.set_facecolor("black")
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(y[0], y[-1])
        ax.set_xlabel(f"{labels[0]} from the centre of the peak")
        ax.set_ylabel(f"{labels[1]} from the centre of the peak")
        ax.set_title("mean profile, half maximum contours")
        ax.legend(fontsize=7, loc="upper right", facecolor="0.6")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="normalised intensity")

    for axis, ax in enumerate(axes):
        x = profiles["offsets"][axis]
        projection = profiles["projection"][axis]
        name = "measured" if ndim == 1 else "measured, summed over the other motor(s)"
        ax.plot(
            x,
            projection / np.nanmax(projection),
            "o",
            color="tab:blue",
            ms=3,
            label=name,
        )
        if "cut" in profiles:
            cut = profiles["cut"][axis]
            ax.plot(
                x,
                cut / np.nanmax(cut),
                "s",
                color="tab:orange",
                ms=3,
                label="measured, cut through the centre",
            )
        for (label, curve), colour in zip(
            curves[axis].items(), ["k", "tab:red", "tab:green"]
        ):
            if np.isfinite(curve).any():
                ax.plot(x, curve, color=colour, lw=1.2, label=label)
        ax.set_xlabel(f"{labels[axis]} from the centre of the peak")
        ax.set_ylabel("normalised intensity")
        ax.set_ylim(-0.05, 1.45)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper right")
    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log(f"saved {path}")
