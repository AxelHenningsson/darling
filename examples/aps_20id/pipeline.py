"""Shared steps of the APS 20-ID batch analysis scripts.

Each of the scripts in this folder (rocking.py, mosa.py, strain.py, strain_mosa.py) sets its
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
