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
from scipy.ndimage import uniform_filter

import darling

# the h5 group of the sample stage motors
SAMPLE_STAGE = "instrument/SMS"


def log(message):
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
        log(f"the steps of {motor} were found from {info['motor']}, its positions are {how}")
        axis = dset.scan_params["motor_names"].index(motor)
        values = np.unique(dset.motors[axis])
        log(f"{os.path.basename(motor)} positions: {np.array2string(values, precision=6)}")
    log(f"data shape {dset.data.shape}, {dset.data.dtype}, {dset.data.nbytes / 1e9:.2f} GB")
    return dset


def remove_background(dset, mode, snr, roi):
    """Threshold the noise and subtract the background, in place.

    Args:
        dset (:obj:`darling.DataSet`): The data set to clean.
        mode (:obj:`str`): One of "dark", "estimate", "auto" or "none".
        snr (:obj:`tuple` of :obj:`float`): Primary and secondary signal to noise threshold.
        roi (:obj:`tuple` of :obj:`int`): The detector roi that the data was loaded with.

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
        log(f"background: darks from {', '.join(names[:4])}{' ...' if len(names) > 4 else ''}")
    elif mode == "estimate":
        mean, sigma = darling.properties.estimate_white_noise(dset.data)
        log("background: white noise estimated from the scan itself")

    mean = np.asarray(mean, dtype=np.float64)
    # a pixel that reads the same value in all dark frames gets a noise floor of one count.
    sigma = np.maximum(np.asarray(sigma, dtype=np.float64), 1.0)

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


def analyse(dset, k, fit, min_intensity):
    """Compute the per-pixel maps of a (cleaned) data set.

    Args:
        dset (:obj:`darling.DataSet`): The data set to analyse.
        k (:obj:`int`): The number of peaks to keep per pixel.
        fit (:obj:`bool`): Fit a Gaussian to each pixel (1D and 2D scans only).
        min_intensity (:obj:`float`): Pixels with a summed intensity below this are masked.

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
    spacing = darling.crystal.lattice_spacing(np.asarray(unit_cell, float), np.asarray(hkl))
    two_theta = 2 * np.degrees(np.arcsin(wavelength / (2 * spacing)))
    log(
        f"reflection {tuple(hkl)}: d = {spacing:.5f} A, energy = {energy:.4f} keV, "
        f"theta = {two_theta / 2:.4f} deg, 2theta = {two_theta:.4f} deg"
    )
    return float(two_theta)


def strain_free_rocking_angle(com_rocking, delta_two_theta, mask, rocking_per_two_theta=0.5):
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


def correct_two_theta(com, strain_axis, coupling_axes, mask, coupling=True, gradient=True):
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
            raise ValueError(f"Expected {len(coupled)} coupling value(s) but got {coupling}")
        fixed += sum(c * term for c, term in zip(coupling_values, coupled))
    if not isinstance(gradient, bool):
        gradient_values = np.asarray(gradient, dtype=np.float64)
        fixed += gradient_values[0] * ramp[0] + gradient_values[1] * ramp[1]

    terms = (coupled if fit_coupling else []) + (ramp if fit_gradient else [])
    offset = float(np.median((target - fixed)[good]))
    if len(terms) > 0:
        keep = good.copy()
        for _ in range(4):
            design = np.column_stack([np.ones(keep.sum())] + [term[keep] for term in terms])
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
    correction = correction + gradient_values[0] * ramp[0] + gradient_values[1] * ramp[1]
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
            raise FileExistsError(f"{path} already exists, set OVERWRITE = True to replace it")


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
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.6), squeeze=False)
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
        fig, axes = plt.subplots(1, len(pairs), figsize=(5.6 * len(pairs), 4.6), squeeze=False)
        for ax, (a, b) in zip(axes[0], pairs):
            other = tuple(axis for axis in range(ndim) if axis not in (a, b))
            image = intensity.sum(axis=other) if other else intensity
            im = ax.pcolormesh(positions[a], positions[b], image.T, cmap="magma", shading="nearest")
            ax.set_xlabel(labels[a])
            ax.set_ylabel(labels[b])
            ax.ticklabel_format(useOffset=False)
            if other:
                ax.set_title(f"summed over {labels[other[0]]}")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="summed intensity (counts)")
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


def _local_significance(z, size, stride=7):
    """Box sums of a noise normalised image, in units of their own noise.

    The image is summed over a box of size x size pixels around each pixel. The level and
    the noise of the box sums are measured from the box sums of the image itself (median and
    scaled median deviation), so that noise which is shared between neighbouring pixels and
    offsets of the whole frame do not count as signal.
    """
    # the sum over the box divided by the square root of the number of pixels in it. Boxes
    # at the edge of the detector hold fewer pixels.
    smooth = uniform_filter(z, size, mode="constant")
    smooth /= np.sqrt(uniform_filter(np.ones_like(z), size, mode="constant")) / size
    sample = smooth[::stride, ::stride]
    smooth -= np.median(sample)
    smooth /= max(_robust_sigma(sample), 1e-12)
    return smooth


def _deviation(values):
    """Values minus their median, in units of their scatter (not changed by a few outliers)."""
    values = np.asarray(values, dtype=np.float64)
    sigma = _robust_sigma(values[np.isfinite(values)])
    return np.nan_to_num((values - np.nanmedian(values)) / (sigma if sigma > 0 else 1.0))


def frame_signal(
    dset,
    mode="auto",
    roi=None,
    sizes=(2, 6, 20),
    pixel_clip=5.0,
    false_alarm=0.01,
    width=1,
    remove_static=True,
    detection=5.0,
    pixel_snr=3.0,
):
    """Search each frame of a scan for a small signal above the noise.

    The data set must hold the data as it was loaded, without the background removed. Each
    frame has its background subtracted and is divided by the noise of each pixel. It is
    then summed over a small box around each pixel, which adds up a signal that is spread
    over the box while the noise averages out. The highest box of a frame, in units of the
    noise of the boxes of that frame, is the local significance of the frame. Pure noise
    also has a highest box (about 5 to 6 sigma on a large detector), so a frame holds signal
    when its highest box stands out from those of the other frames of the scan. The highest
    boxes of frames of noise follow an extreme value (Gumbel) distribution, which is fitted
    to the frames of the scan (by their median and median deviation, so that a few frames
    with signal do not change it). The threshold is the height that noise reaches in any
    frame and box size of the scan with a probability of false_alarm.

    Args:
        dset (:obj:`darling.DataSet`): The data set as loaded, see load().
        mode (:obj:`str`): Where the background and the noise of each pixel are taken from.
            "dark" uses the dark frames of the scan, "scan" the scan itself (the median of
            each pixel over the scan and its scatter, which needs signal in less than half
            of the frames). "auto" is "dark" when the scan has at least 3 dark frames,
            else "scan".
        roi (:obj:`tuple` of :obj:`int`): The detector roi that the data was loaded with.
        sizes (:obj:`tuple` of :obj:`int`): The side lengths of the boxes, in pixels.
        pixel_clip (:obj:`float`): A single pixel counts for at most this many times its
            noise, so that one hot readout does not make a box significant.
        false_alarm (:obj:`float`): The probability that a scan of only noise has a frame
            above the threshold.
        width (:obj:`int`): The number of neighbouring frames that are summed before the
            search (an odd number), for a signal that stays over several frames of the scan.
        remove_static (:obj:`bool`): Subtract the mean of all the frames of the scan from
            each frame, so that what is the same in all the frames does not count.
        detection (:obj:`float`): A frame stands out in a metric when it is this many times
            the scatter between the frames away from the median frame.
        pixel_snr (:obj:`float`): The threshold of the metric that measures the bright area
            of the frame, after it is smoothed with the middle one of the box sizes.

    Returns:
        :obj:`dict`: With, for each box size and each frame, shape=(len(sizes), frames):

            - peak: the highest box of the frame, in units of the noise of the boxes.
            - chance: the probability that noise gives a box this high somewhere in the scan.
            - row, column: the detector pixel at the centre of the highest box.

            metrics, a list with one dict for each metric of the frames (see frame_signal.py
            for what they are) with the keys name, unit, values (one for each frame),
            deviation (values minus their median over the scan, in units of their scatter
            over the scan), found (True for the frames that stand out) and two_sided,

            and threshold (the peak above which a frame holds signal, for each box size),
            best (index of the box size with the most significant frame), strongest
            (index of that frame), the images for the best box size strongest_frame (the box
            sums of the strongest frame), max_frame (the highest box sum of each pixel over
            the scan), mean_frame (the box sums of the mean of all the frames), mean_peak
            (the highest box of the mean frame for each size, with mean_row, mean_column),
            reference ("dark" or "scan"), dark_frames, background_mean, background_sigma.
    """
    reader, scan_id = dset.reader, dset.scan_params["scan_id"]
    data = dset.data.reshape(*dset.data.shape[:2], -1)
    frames = data.shape[2]
    repeats = dset.scan_params.get("frames_per_position", 1)

    darks = None
    if mode in ("auto", "dark") and len(reader.config.get_dark_files(scan_id)) > 0:
        darks = reader.dark_frames(scan_id, roi)
    if mode == "dark" and (darks is None or len(darks) < 3):
        raise ValueError(f"BACKGROUND = 'dark' needs at least 3 dark frames for scan {scan_id}")
    if darks is not None and len(darks) < 3:
        darks = None

    if darks is not None:
        # the data is the sum of several frames per motor position, so is its background.
        mean = (darks.mean(axis=0, dtype=np.float64) * repeats).astype(np.float32)
        sigma = (darks.std(axis=0, dtype=np.float64) * np.sqrt(repeats)).astype(np.float32)
        log(f"background: mean of {len(darks)} dark frames")
    else:
        mean = np.empty(data.shape[:2], dtype=np.float32)
        sigma = np.empty(data.shape[:2], dtype=np.float32)
        # row by row, to not make a float copy of the data
        for row in range(data.shape[0]):
            values = data[row].astype(np.float32)
            mean[row] = np.median(values, axis=1)
            sigma[row] = 1.4826 * np.median(np.abs(values - mean[row][:, None]), axis=1)
        log("background: median of each pixel over the scan")
    # a pixel that reads the same value in all the frames gets a noise floor of one count.
    sigma = np.maximum(sigma, 1.0)

    # what is the same in all the frames: the mean frame, in units of the noise
    static = np.zeros(data.shape[:2], dtype=np.float32)
    for i in range(frames):
        static += np.clip((data[..., i] - mean) / sigma, -pixel_clip, pixel_clip) / frames
    if remove_static:
        log("subtracted the mean of all the frames from each frame")

    cache = {}

    def normalised(i):
        # frame i and its neighbours along the scan, in units of the noise
        first, last = max(i - width // 2, 0), min(i + width // 2, frames - 1)
        for j in range(first, last + 1):
            if j not in cache:
                cache[j] = np.clip((data[..., j] - mean) / sigma, -pixel_clip, pixel_clip)
                if remove_static:
                    cache[j] -= static
        for j in [j for j in cache if j < first]:
            del cache[j]
        if first == last:
            return cache[i]
        return sum(cache[j] for j in range(first, last + 1)) / np.sqrt(last - first + 1)

    peak = np.empty((len(sizes), frames))
    position = np.empty((len(sizes), frames), dtype=int)
    max_frames = np.full((len(sizes), *data.shape[:2]), -np.inf, dtype=np.float32)
    names = [
        "summed intensity",
        f"area above {pixel_snr:g} sigma",
        "spread of the smoothed frame",
        "skewness of the smoothed frame",
        "centroid along the rows",
        "centroid along the columns",
        "correlation with the frame before",
    ]
    other = {name: np.full(frames, np.nan) for name in names}
    # weights of the first moments, such that noise gives a moment with a spread of one
    row_weights = np.arange(data.shape[0]) - (data.shape[0] - 1) / 2
    row_weights /= np.sqrt(max((row_weights**2).sum() * data.shape[1], 1))
    column_weights = np.arange(data.shape[1]) - (data.shape[1] - 1) / 2
    column_weights /= np.sqrt(max((column_weights**2).sum() * data.shape[0], 1))
    middle = len(sizes) // 2
    before = []
    for i in range(frames):
        z = normalised(i)
        for s, size in enumerate(sizes):
            boxes = _local_significance(z, size)
            position[s, i] = np.argmax(boxes)
            peak[s, i] = boxes.flat[position[s, i]]
            np.maximum(max_frames[s], boxes, out=max_frames[s])
            if s == middle:
                # one value for each box, to compare with the frame before (the last one
                # that shares no frame with this one when neighbouring frames are summed)
                before.append(boxes[size // 2 :: size, size // 2 :: size].ravel())
                if len(before) > width:
                    other[names[6]][i] = np.corrcoef(before[-1], before.pop(0))[0, 1]
                # the statistics of the frame after it is smoothed with this box, which
                # takes away the noise of the single pixels
                average, spread = boxes.mean(dtype=np.float64), boxes.std(dtype=np.float64)
                other[names[1]][i] = np.count_nonzero(boxes > pixel_snr)
                other[names[2]][i] = spread
                cubed = np.mean((boxes - average) ** 3, dtype=np.float64)
                other[names[3]][i] = cubed / max(spread, 1e-12) ** 3
        other[names[0]][i] = z.sum(dtype=np.float64) / np.sqrt(z.size)
        other[names[4]][i] = row_weights @ z.sum(axis=1, dtype=np.float64)
        other[names[5]][i] = column_weights @ z.sum(axis=0, dtype=np.float64)
        if (i + 1) % 50 == 0:
            log(f"searched {i + 1} of the {frames} frames")

    # the distribution of the highest box of a frame of noise (Gumbel), from the median and
    # the median deviation of the frames: median = location - scale * log(log(2)) and
    # median deviation = 0.767 * scale.
    typical = np.median(peak, axis=1, keepdims=True)
    scale = np.median(np.abs(peak - typical), axis=1, keepdims=True) / 0.767
    scale = np.maximum(scale, 0.05)
    location = typical + scale * np.log(np.log(2))
    trials = peak.size
    chance = -np.expm1(-np.exp(-(peak - location) / scale))
    chance = -np.expm1(trials * np.log1p(-np.minimum(chance, 1 - 1e-12)))
    threshold = (location - scale * np.log(-np.log1p(-false_alarm) / trials))[:, 0]
    best, strongest = np.unravel_index(np.argmin(chance - 1e-9 * peak), peak.shape)

    # the mean of all the frames holds what is there in all of them
    mean_frame = static * np.sqrt(frames)
    mean_boxes = [_local_significance(mean_frame, size) for size in sizes]
    mean_position = np.array([np.argmax(boxes) for boxes in mean_boxes])

    row0, column0 = (roi[0], roi[2]) if roi else (0, 0)
    rows, columns = np.unravel_index(position, data.shape[:2])
    mean_rows, mean_columns = np.unravel_index(mean_position, data.shape[:2])

    # all the metrics of the frames, and the frames that stand out in each of them
    metrics = []
    for s, size in enumerate(sizes):
        metrics.append(
            {
                "name": f"highest box, {size} x {size} pixels",
                "unit": "sigma",
                "values": peak[s],
                "deviation": _deviation(peak[s]),
                "found": peak[s] > threshold[s],
                "threshold": float(threshold[s]),
            }
        )
    for s, size in enumerate(sizes):
        # how far the highest box is from where it usually is
        distance = np.hypot(rows[s] - np.median(rows[s]), columns[s] - np.median(columns[s]))
        metrics.append(
            {
                "name": f"distance of the highest box, {size} x {size} pixels",
                "unit": "pixels",
                "values": distance,
                "deviation": _deviation(distance),
            }
        )
    units = ["sigma", "pixels", "sigma", "", "sigma", "sigma", ""]
    for name, unit in zip(names, units):
        metrics.append(
            {"name": name, "unit": unit, "values": other[name], "deviation": _deviation(other[name])}
        )
        metrics[-1]["two_sided"] = name.startswith("centroid")
    for metric in metrics:
        metric.setdefault("two_sided", False)
        if "found" not in metric:
            deviation = metric["deviation"]
            metric["found"] = (np.abs(deviation) if metric["two_sided"] else deviation) > detection

    return {
        "metrics": metrics,
        "sizes": np.array(sizes),
        "peak": peak,
        "chance": chance,
        "threshold": threshold,
        "row": rows + row0,
        "column": columns + column0,
        "best": int(best),
        "strongest": int(strongest),
        "strongest_frame": _local_significance(normalised(strongest), sizes[best]),
        "max_frame": max_frames[best],
        "mean_frame": mean_boxes[best],
        "mean_peak": np.array([boxes.max() for boxes in mean_boxes]),
        "mean_row": mean_rows + row0,
        "mean_column": mean_columns + column0,
        "reference": "dark" if darks is not None else "scan",
        "dark_frames": 0 if darks is None else len(darks),
        "background_mean": mean,
        "background_sigma": sigma,
    }


def signal_figure(x, xlabel, signal, roi, path, suptitle=None):
    """Write the search for signal in the frames of a scan to a png file, see frame_signal().

    Args:
        x (:obj:`numpy.ndarray`): The motor position (or the number) of each frame.
        xlabel (:obj:`str`): The label of x.
        signal (:obj:`dict`): The output of frame_signal().
        roi (:obj:`tuple` of :obj:`int`): The detector roi that the data was loaded with.
        path (:obj:`str`): The png file to write.
        suptitle (:obj:`str`): Title of the figure.
    """
    sizes, best, strongest = signal["sizes"], signal["best"], signal["strongest"]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.8))

    ax = axes[0, 0]
    for s, size in enumerate(sizes):
        (line,) = ax.plot(
            x, signal["peak"][s], "o-", markersize=3, linewidth=1, label=f"{size} x {size} pixels"
        )
        ax.axhline(signal["threshold"][s], color=line.get_color(), linestyle="--", linewidth=1)
        found = signal["peak"][s] > signal["threshold"][s]
        ax.plot(x[found], signal["peak"][s][found], "o", markersize=9, mfc="none", color="k")
    ax.plot([], [], "--", color="0.4", linewidth=1, label="threshold")
    ax.plot([], [], "o", markersize=9, mfc="none", color="k", label="signal")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("highest box of the frame (sigma)")
    ax.set_title("local significance of each frame")
    ax.ticklabel_format(axis="x", useOffset=False)
    ax.legend(loc="best", frameon=False, title="box size", fontsize=8)

    rows, columns = signal["max_frame"].shape
    row0, column0 = (roi[0], roi[2]) if roi else (0, 0)
    extent = (column0 - 0.5, column0 + columns - 0.5, row0 + rows - 0.5, row0 - 0.5)
    size = sizes[best]
    spot = (signal["column"][best, strongest], signal["row"][best, strongest])
    images = [
        (axes[0, 1], signal["max_frame"], "highest of all the frames", None),
        (
            axes[1, 0],
            signal["strongest_frame"],
            f"strongest frame ({xlabel} = {x[strongest]:.6g})",
            spot,
        ),
        (axes[1, 1], signal["mean_frame"], "mean of all the frames", None),
    ]
    for ax, image, title, mark in images:
        vmax = max(np.max(image), 6.0)
        im = ax.imshow(
            image, cmap="magma", vmin=0, vmax=vmax, extent=extent, interpolation="nearest"
        )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="sigma")
        if mark is not None:
            ax.plot(*mark, "o", markersize=18, mfc="none", color="cyan")
        ax.set_title(f"{title}, {size} x {size} pixel boxes", fontsize=10)
        ax.set_xlabel("detector column")
        ax.set_ylabel("detector row")
    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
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
    fig, axes = plt.subplots(rows, columns, figsize=(15, 2.7 * rows), sharex=True, squeeze=False)
    axes = axes.ravel()
    for ax, metric in zip(axes, metrics):
        values, found = metric["values"], metric["found"]
        finite = values[np.isfinite(values)]
        median, sigma = np.median(finite), _robust_sigma(finite)
        if "threshold" in metric:
            ax.axhline(metric["threshold"], color="0.4", linestyle="--", linewidth=1)
        else:
            low = median - detection * sigma if metric["two_sided"] else median
            ax.axhspan(low, median + detection * sigma, color="0.9")
        ax.axhline(median, color="0.6", linewidth=0.8)
        ax.plot(x, values, "o-", color="tab:blue", markersize=2.5, linewidth=0.8)
        ax.plot(x[found], values[found], "o", color="tab:red", markersize=5)
        unit = f" ({metric['unit']})" if metric["unit"] else ""
        ax.set_title(metric["name"] + unit, fontsize=9)
        ax.ticklabel_format(axis="x", useOffset=False)
    ax = axes[len(metrics)]
    count = np.sum([metric["found"] for metric in metrics], axis=0)
    ax.bar(x, count, width=np.ptp(x) / len(x), color="tab:red")
    ax.set_title("number of metrics that the frame stands out in", fontsize=9)
    for ax in axes[len(metrics) + 1 :]:
        ax.set_visible(False)
    for ax in axes[-columns:]:
        ax.set_xlabel(xlabel)
    for ax in axes[len(metrics) + 1 - columns : len(metrics) + 1]:
        ax.set_xlabel(xlabel)
        ax.tick_params(labelbottom=True)
    if suptitle:
        fig.suptitle(suptitle)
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
        result["labels"] = [short_motor_name(p) for p in json.loads(f.attrs["motor_names"])]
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
        raise ValueError("No Gaussian fit was saved for this scan, run it again with FIT = True")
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
    ok &= np.isfinite(centres).all(axis=-1) & np.isfinite(covariances).all(axis=(-1, -2))
    for axis, positions in enumerate(motor_positions(result["motors"])):
        span = positions.max() - positions.min()
        step = np.median(np.abs(np.diff(positions))) if len(positions) > 1 else 0.0
        ok &= (centres[..., axis] > positions.min()) & (centres[..., axis] < positions.max())
        with np.errstate(invalid="ignore"):
            ok &= (variance[..., axis] > (step / FWHM) ** 2) & (variance[..., axis] < span**2)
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
        # the bin of each motor position for each pixel, -1 when outside of the profile
        offset = positions[axis][None, :] - centre[:, None]
        i = np.floor((offset - bins[axis][0][0]) / (bins[axis][0][1] - bins[axis][0][0]))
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
        # bins that only a few pixels reach are noisy and are left out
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
        keep = np.random.default_rng(seed).choice(len(sigmas), max_pixels, replace=False)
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
        u, v = (xy[0] - x0) / sx, (xy[1] - y0) / sy
        return amplitude * np.exp(-0.5 * (u**2 + v**2 - 2 * rho * u * v) / (1 - rho**2)) + offset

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
        p, _ = curve_fit(model, (x[valid], y[valid]), joint[valid], p0=start, bounds=bounds)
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


def reciprocal_covariance(covariance, rocking_axis, strain_axis, two_theta, per_two_theta, scale):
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
    transform[1, strain_axis] = -np.radians(scale) / (2 * np.tan(np.radians(two_theta / 2)))
    return transform @ np.asarray(covariance) @ transform.T


def resolution_figure(result, profiles, quality, ok, curves, ellipses, path, suptitle=None):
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
    ax.imshow(np.where(ok, np.nan, 1.0), cmap="gray", vmin=0, vmax=1.5, alpha=0.75,
              interpolation="nearest")
    ax.set_title(f"fit quality, {ok.sum()} pixels used (others in grey)")
    ax.set_xlabel("detector column")
    ax.set_ylabel("detector row")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="R squared")

    if joint is not None:
        ax = axes.pop(0)
        x, y = profiles["offsets"]
        im = ax.pcolormesh(x, y, (joint / np.nanmax(joint)).T, cmap="magma", shading="nearest")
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
        ax.plot(x, projection / np.nanmax(projection), "o", color="tab:blue", ms=3, label=name)
        if "cut" in profiles:
            cut = profiles["cut"][axis]
            ax.plot(x, cut / np.nanmax(cut), "s", color="tab:orange", ms=3,
                    label="measured, cut through the centre")
        for (label, curve), colour in zip(curves[axis].items(), ["k", "tab:red", "tab:green"]):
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
