"""Functions shared by the ESRF ID03 batch scripts, see process.py and watchdog.py.

The raw data of an ESRF session is laid out as

    RAW_DATA/<sample>/<sample>_<dataset>/<sample>_<dataset>.h5

where the h5 file holds one entry per scan ("1.1", "2.1", ...). The results are written to
the same relative path under PROCESSED_DATA, one set of files per scan:

    PROCESSED_DATA/<sample>/<sample>_<dataset>/<sample>_<dataset>_<scan>.dar5
    PROCESSED_DATA/<sample>/<sample>_<dataset>/<sample>_<dataset>_<scan>_maps.h5
    PROCESSED_DATA/<sample>/<sample>_<dataset>/<sample>_<dataset>_<scan>.png
"""

import csv
import os
import time
import traceback

# the scan files are read while the beamline is still writing to them
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import darling

FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))

# the motor that sets the energy, the Bragg angle of the monochromator
ENERGY_MOTOR = "ccmth"

# a scan is flagged when the counts at an end of its range are above this fraction of the maximum
EDGE_WARNING = 0.2

SUMMARY_COLUMNS = [
    "time",
    "dataset",
    "scan",
    "kind",
    "command",
    "shape",
    "status",
    "pixels",
    "centre",
    "fwhm",
    "at_edge",
    "seconds",
]


def log(message):
    """Print a message with the time of day in front.

    Args:
        message (:obj:`str`): The message to print.
    """
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def master_files(raw_dir):
    """Find the h5 file of every dataset under the raw data folder.

    The h5 file of a dataset has the name of the folder it is in, which separates it from
    the detector files in the scan folders below.

    Args:
        raw_dir (:obj:`str`): The RAW_DATA folder of the session, or any folder below it.

    Returns:
        :obj:`list` of :obj:`str`: Absolute paths to the h5 files, sorted.
    """
    found = []
    for directory, _, files in os.walk(raw_dir):
        name = os.path.basename(os.path.normpath(directory)) + ".h5"
        if name in files:
            found.append(os.path.join(directory, name))
    return sorted(found)


def scan_ids(h5file, suffix=".1"):
    """The scans of a dataset, in the order they were collected.

    Args:
        h5file (:obj:`str`): Absolute path to the h5 file of the dataset.
        suffix (:obj:`str`): Only scan ids that end with this are returned. Defaults to
            ".1", the entries that hold the detector images.

    Returns:
        :obj:`list` of :obj:`str`: The scan ids, e.g ["1.1", "2.1"].
    """
    try:
        with h5py.File(h5file, "r") as h5f:
            keys = [key for key in h5f.keys() if key.endswith(suffix)]
    except OSError:
        # the file is being created
        return []

    def number(key):
        """The scan number in front of the suffix."""
        try:
            return float(key.split(".")[0])
        except ValueError:
            return np.inf

    return sorted(keys, key=number)


def is_finished(h5file, scan_id):
    """True when the beamline has closed the scan.

    Args:
        h5file (:obj:`str`): Absolute path to the h5 file of the dataset.
        scan_id (:obj:`str`): The scan id, e.g "1.1".

    Returns:
        :obj:`bool`: True when the scan entry holds its end time.
    """
    try:
        with h5py.File(h5file, "r") as h5f:
            return "end_time" in h5f[scan_id]
    except (OSError, KeyError):
        return False


def scan_kind(scan_params, energy_motor=ENERGY_MOTOR):
    """Name the type of a scan from the motors that were scanned.

    Args:
        scan_params (:obj:`dict`): The scan parameters of the data set.
        energy_motor (:obj:`str`): Name of the motor that sets the energy.

    Returns:
        :obj:`str`: "frames" for a scan without motors (loopscan, darks), "rocking" for one
            motor, "mosa" for two motors and "other" for anything else. When one of the
            motors is the energy motor the scan is an "energy" scan (one motor), an
            "energy_rocking" scan (two motors) or an "energy_mosa" scan (three motors).
    """
    motor_names = scan_params.get("motor_names")
    if motor_names is None:
        return "frames"
    number = len(motor_names)
    if any(_short(name) == energy_motor for name in motor_names):
        return {1: "energy", 2: "energy_rocking", 3: "energy_mosa"}.get(number, "other")
    return {1: "rocking", 2: "mosa"}.get(number, "other")


def _short(motor_name):
    """The name of a motor without its path in the h5 file."""
    parts = [part for part in motor_name.split("/") if part not in ("data", "value")]
    return parts[-1]


def relative_strain(energy_angle, reference=None):
    """Relative strain from the Bragg angle of the monochromator at which a pixel diffracts.

    In an energy scan the sample and the detector stay where they are and the wavelength
    is changed, so the lattice spacing that diffracts is proportional to the wavelength,

        strain = delta d / d = wavelength / reference wavelength - 1

    The wavelength is taken from darling.diffraction.ccmth_to_wavelength().

    Args:
        energy_angle (:obj:`numpy.ndarray`): Centre of mass of the energy motor in degrees,
            shape=(a, b).
        reference (:obj:`float`): The angle that is zero strain. Defaults to None, in which
            case the median over the map is used.

    Returns:
        :obj:`numpy.ndarray`: The relative strain map of shape=(a, b).
    """
    if reference is None:
        reference = np.nanmedian(energy_angle)
    wavelength = darling.diffraction.ccmth_to_wavelength(energy_angle)
    return wavelength / darling.diffraction.ccmth_to_wavelength(reference) - 1.0


def energy_series(h5file, energy_motor=ENERGY_MOTOR, minimum=3):
    """Find the scans of a dataset that repeat one scan at a series of energies.

    At ID03 the strain is measured by repeating a rocking or a mosa scan while the energy is
    stepped between the scans. Such a series is recognised as finished scans with the same
    scanned motors and number of points, each at its own position of the energy motor.

    Args:
        h5file (:obj:`str`): Absolute path to the h5 file of the dataset.
        energy_motor (:obj:`str`): Name of the motor that sets the energy.
        minimum (:obj:`int`): Smallest number of energies that make a series. Defaults to 3.

    Returns:
        :obj:`tuple`: The scan ids of the series in the order they were collected, and the
            path of the energy motor in the scan entries. Both are None when the dataset
            holds no series.
    """
    path = f"instrument/positioners/{energy_motor}"
    groups = {}
    try:
        with h5py.File(h5file, "r") as h5f:
            for scan_id in scan_ids(h5file):
                entry = h5f[scan_id]
                if "end_time" not in entry or "title" not in entry or path not in entry:
                    continue
                words = entry["title"][()].decode("utf-8").split()
                position = np.ravel(entry[path][()])
                if position.size != 1 or energy_motor in words:
                    continue
                # the command and the names of its motors, and the number of points
                key = tuple(w for w in words if not _is_number(w)) + (
                    len(words),
                    words[3] if len(words) > 3 else "",
                )
                groups.setdefault(key, []).append((scan_id, float(position[0])))
    except (OSError, KeyError):
        return None, None
    for members in groups.values():
        positions = np.array([position for _, position in members])
        distinct = np.unique(np.round(positions, 6)).size
        if len(members) >= minimum and distinct == len(members):
            return [scan_id for scan_id, _ in members], path
    return None, None


def _is_number(word):
    """True when a word of a scan command is a number."""
    try:
        float(word)
        return True
    except ValueError:
        return False


def output_base(h5file, scan_id, raw_dir, processed_dir):
    """The path of the result files of a scan, without the file extension.

    Args:
        h5file (:obj:`str`): Absolute path to the h5 file of the dataset.
        scan_id (:obj:`str`): The scan id, e.g "1.1".
        raw_dir (:obj:`str`): The RAW_DATA folder.
        processed_dir (:obj:`str`): The PROCESSED_DATA folder.

    Returns:
        :obj:`str`: processed_dir/<path of the dataset below raw_dir>/<dataset>_<scan>.
    """
    relative = os.path.relpath(os.path.dirname(h5file), raw_dir)
    dataset = os.path.splitext(os.path.basename(h5file))[0]
    return os.path.join(processed_dir, relative, f"{dataset}_{scan_id}")


def remove_background(dset, snr=4.0):
    """Subtract the background of each pixel, estimated from the scan itself.

    The mean and the noise of each detector pixel are estimated from its readouts over the
    scan, see darling.properties.estimate_white_noise(). Counts below mean + snr * noise are
    set to zero. This needs the diffraction signal to be sparse: each pixel must be dark in
    most of the frames.

    Args:
        dset (:obj:`darling.DataSet`): The data set, changed in place.
        snr (:obj:`float`): Number of standard deviations of the noise that is removed on
            top of the mean. Defaults to 4.

    Returns:
        :obj:`tuple` of :obj:`numpy.ndarray`: The mean and the standard deviation of the
            background, both of shape=(a, b).
    """
    mean, std = darling.properties.estimate_white_noise(dset.data)
    level = np.clip(np.ceil(mean + snr * std), 0, np.iinfo(np.uint16).max)
    dset.subtract(level.astype(np.uint16))
    return mean, std


def compute_maps(dset):
    """Intensity, centre of mass and width of the distribution of each pixel.

    Args:
        dset (:obj:`darling.DataSet`): The background subtracted data set.

    Returns:
        :obj:`dict`: "intensity" of shape=(a, b), the summed counts. For scans with motors
            also "mean" of shape=(a, b, k), the centre of mass in each of the k motors,
            "covariance" of shape=(a, b, k, k) and "fwhm" of shape=(a, b, k). Pixels
            without signal are nan in these. When the energy motor is one of the motors,
            also "strain" of shape=(a, b), see relative_strain().
    """
    data = dset.data
    intensity = data.reshape(*data.shape[:2], -1).sum(axis=-1, dtype=np.float64)
    maps = {"intensity": intensity}
    if dset.motors is None or scan_kind(dset.scan_params) == "frames":
        return maps

    mean, covariance = darling.properties.moments(data, dset.motors)
    mean = np.asarray(mean, dtype=np.float64).reshape(*data.shape[:2], -1)
    k = mean.shape[-1]
    covariance = np.asarray(covariance, dtype=np.float64).reshape(*data.shape[:2], k, k)
    variance = np.clip(np.einsum("abkk->abk", covariance), 0, None)

    empty = intensity <= 0
    mean[empty] = np.nan
    covariance[empty] = np.nan
    fwhm = FWHM_PER_SIGMA * np.sqrt(variance)
    fwhm[empty] = np.nan

    maps.update(mean=mean, covariance=covariance, fwhm=fwhm)
    labels = motor_labels(dset)
    if ENERGY_MOTOR in labels:
        maps["strain"] = relative_strain(mean[..., labels.index(ENERGY_MOTOR)])
    return maps


def signal_mask(intensity, fraction=0.05):
    """Pixels that hold signal.

    Args:
        intensity (:obj:`numpy.ndarray`): The summed counts of each pixel, shape=(a, b).
        fraction (:obj:`float`): A pixel holds signal when its intensity is above this
            fraction of the 99th percentile of the pixels with counts. Defaults to 0.05.

    Returns:
        :obj:`numpy.ndarray`: Boolean mask of shape=(a, b).
    """
    lit = intensity[intensity > 0]
    if lit.size == 0:
        return np.zeros(intensity.shape, dtype=bool)
    return intensity > fraction * np.percentile(lit, 99)


def motor_labels(dset):
    """Short names of the scanned motors.

    Args:
        dset (:obj:`darling.DataSet`): The data set.

    Returns:
        :obj:`list` of :obj:`str`: One name per motor, e.g ["chi", "diffry"].
    """
    names = dset.scan_params.get("motor_names") or []
    return [_short(name) for name in names]


def motor_axes(dset):
    """The positions of each scanned motor along its own axis of the scan grid.

    Args:
        dset (:obj:`darling.DataSet`): The data set.

    Returns:
        :obj:`list` of :obj:`numpy.ndarray`: One 1D array per motor.
    """
    motors = np.asarray(dset.motors)
    axes = []
    for k in range(motors.shape[0]):
        index = [0] * (motors.ndim - 1)
        index[k] = slice(None)
        axes.append(np.asarray(motors[(k, *index)], dtype=np.float64))
    return axes


def summarise(dset, maps):
    """Numbers that tell at a glance whether a scan covered the peak.

    Args:
        dset (:obj:`darling.DataSet`): The data set.
        maps (:obj:`dict`): The maps from compute_maps().

    Returns:
        :obj:`dict`: "pixels", the number of pixels with signal. For scans with motors also
            "centre" and "fwhm", the median over the sample for each motor, and "at_edge",
            the intensity at the first or the last position of each motor (the larger of
            the two) relative to the maximum of its profile. A value that is not small
            means that the scan range cut the peak.
    """
    mask = signal_mask(maps["intensity"])
    summary = {"pixels": int(mask.sum())}
    if "mean" not in maps or not mask.any():
        return summary

    summary["centre"] = [
        float(np.nanmedian(m[mask])) for m in maps["mean"].T.swapaxes(1, 2)
    ]
    summary["fwhm"] = [
        float(np.nanmedian(m[mask])) for m in maps["fwhm"].T.swapaxes(1, 2)
    ]

    at_edge = []
    scan_axes = tuple(range(2, dset.data.ndim))
    for axis in scan_axes:
        other = tuple(a - 1 for a in scan_axes if a != axis)
        profile = dset.data[mask].sum(axis=(0, *other), dtype=np.float64)
        top = profile.max()
        at_edge.append(float(max(profile[0], profile[-1]) / top) if top > 0 else 0.0)
    summary["at_edge"] = at_edge
    return summary


def save_maps(path, maps, dset, summary):
    """Write the maps of a scan to an h5 file.

    Args:
        path (:obj:`str`): Absolute path of the file to write.
        maps (:obj:`dict`): The maps from compute_maps().
        dset (:obj:`darling.DataSet`): The data set, for the motors and the scan command.
        summary (:obj:`dict`): The numbers from summarise(), stored as attributes.
    """
    with h5py.File(path, "w") as h5f:
        for name, values in maps.items():
            h5f.create_dataset(name, data=values, compression="gzip")
        if dset.motors is not None:
            h5f.create_dataset("motors", data=dset.motors)
        h5f.attrs["darling-version"] = darling.__version__
        h5f.attrs["h5file"] = str(dset.h5file)
        h5f.attrs["scan_command"] = str(dset.scan_params.get("scan_command", ""))
        h5f.attrs["motor_names"] = ", ".join(motor_labels(dset))
        for name, value in summary.items():
            h5f.attrs[name] = value


def _show(ax, image, title, cmap, symmetric=False, label=None):
    """Draw one map with a colour bar."""
    finite = image[np.isfinite(image)]
    if finite.size:
        low, high = np.percentile(finite, [1, 99])
        if symmetric:
            centre = np.median(finite)
            half = max(high - centre, centre - low)
            low, high = centre - half, centre + half
    else:
        low, high = 0, 1
    im = ax.imshow(image, cmap=cmap, vmin=low, vmax=high, interpolation="nearest")
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    bar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    if label:
        bar.set_label(label, fontsize=8)


def overview_figure(path, dset, maps, title):
    """Write a quick-look figure of a scan to a png file.

    A scan without motors shows the summed image. A scan over one motor shows the
    intensity, the centre of mass and the width, and the curve of the sample over the
    motor. A scan over two motors shows the intensity, the mosaicity map in colour, the
    centre of mass and the width in both motors, and the intensity over the two motors.
    When the energy was scanned the strain map takes the place of the mosaicity map, and
    for a series of mosa scans over the energy both are shown.

    Args:
        path (:obj:`str`): Absolute path of the png file to write.
        dset (:obj:`darling.DataSet`): The background subtracted data set.
        maps (:obj:`dict`): The maps from compute_maps().
        title (:obj:`str`): Title of the figure.
    """
    intensity = maps["intensity"]
    mask = signal_mask(intensity)
    labels = motor_labels(dset)
    number = len(labels) if "mean" in maps else 0
    strain = np.where(mask, maps["strain"], np.nan) * 1e4 if "strain" in maps else None

    def centre(k):
        """Centre of mass map of motor k, nan outside of the sample."""
        return np.where(mask, maps["mean"][..., k], np.nan)

    def width(k):
        """Width map of motor k, nan outside of the sample."""
        return np.where(mask, maps["fwhm"][..., k], np.nan)

    def mosaicity(ax, first, second):
        """Draw the colour map of two centre of mass maps."""
        mean = np.stack([centre(first), centre(second)], axis=-1)
        rgb, _, _ = darling.transforms.rgb(mean, norm="dynamic")
        ax.imshow(np.where(mask[..., None], rgb, 1.0), interpolation="nearest")
        ax.set_title(f"mosaicity, {labels[first]} and {labels[second]}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    if number == 0:
        fig, ax = plt.subplots(1, 1, figsize=(6, 5))
        _show(ax, intensity, "summed counts", "magma")

    elif number == 1:
        fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
        _show(axes[0], intensity, "summed counts", "magma")
        if strain is None:
            _show(axes[1], centre(0), f"centre of mass, {labels[0]}", "RdBu_r", True)
        else:
            _show(axes[1], strain, "relative strain (1e-4)", "RdBu_r", True)
        _show(axes[2], width(0), f"fwhm, {labels[0]}", "viridis")
        x = motor_axes(dset)[0]
        curve = dset.data[mask].sum(axis=0, dtype=np.float64) if mask.any() else 0 * x
        axes[3].plot(x, curve, "k.-")
        axes[3].set_xlabel(labels[0])
        axes[3].set_ylabel("counts over the sample")

    else:
        fig, axes = plt.subplots(2, 4, figsize=(18, 8.4))
        _show(axes[0, 0], intensity, "summed counts", "magma")
        energy = labels.index(ENERGY_MOTOR) if ENERGY_MOTOR in labels else None
        others = [k for k in range(number) if k != energy][:2]

        if number == 2 and energy is None:
            mosaicity(axes[0, 1], 0, 1)
            shown = [0, 1]
        elif number == 2:
            _show(axes[0, 1], strain, "relative strain (1e-4)", "RdBu_r", True)
            shown = [0, 1]
        else:
            mosaicity(axes[0, 1], *others)
            shown = [others[0], energy if energy is not None else others[1]]

        for column, k in enumerate(shown):
            if k == energy and number > 2:
                _show(
                    axes[0, 2 + column],
                    strain,
                    "relative strain (1e-4)",
                    "RdBu_r",
                    True,
                )
            else:
                _show(
                    axes[0, 2 + column],
                    centre(k),
                    f"centre of mass, {labels[k]}",
                    "RdBu_r",
                    True,
                )
            _show(axes[1, 2 + column], width(k), f"fwhm, {labels[k]}", "viridis")

        # the counts of the sample over the first two of the shown motors
        grids = motor_axes(dset)
        scan_axes = list(range(1, dset.data.ndim - 1))
        keep = [shown[0] + 1, shown[1] + 1]
        summed = tuple(a for a in scan_axes if a not in keep)
        if mask.any():
            heat = dset.data[mask].sum(axis=(0, *summed), dtype=np.float64)
            if keep[0] > keep[1]:
                heat = heat.T
        else:
            heat = np.zeros((len(grids[shown[0]]), len(grids[shown[1]])))
        x, y = grids[shown[0]], grids[shown[1]]
        axes[1, 0].imshow(
            heat.T,
            origin="lower",
            aspect="auto",
            cmap="magma",
            extent=[x[0], x[-1], y[0], y[-1]],
        )
        axes[1, 0].set_xlabel(labels[shown[0]])
        axes[1, 0].set_ylabel(labels[shown[1]])
        axes[1, 0].set_title("counts over the two motors", fontsize=10)
        for k, profile, colour in (
            (shown[0], heat.sum(axis=1), "C0"),
            (shown[1], heat.sum(axis=0), "C1"),
        ):
            position = np.linspace(0, 1, len(profile))
            top = profile.max() if profile.max() > 0 else 1.0
            axes[1, 1].plot(position, profile / top, colour, label=labels[k])
        axes[1, 1].set_xlabel("position in the scan range")
        axes[1, 1].set_ylabel("counts over the sample, relative")
        axes[1, 1].legend(frameon=False)

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def append_summary(processed_dir, row):
    """Add one line to the summary table of the session.

    Args:
        processed_dir (:obj:`str`): The PROCESSED_DATA folder, the table is summary.csv in it.
        row (:obj:`dict`): Values for the columns in SUMMARY_COLUMNS, missing ones are left empty.
    """
    path = os.path.join(processed_dir, "summary.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow(row)


def _numbers(values, digits=5):
    """Format a list of numbers for the log and the summary table."""
    return " ".join(f"{value:.{digits}g}" for value in values)


def process_scan(
    h5file,
    scan_id,
    raw_dir,
    processed_dir,
    roi=None,
    snr=4.0,
    save_dar5=True,
    overwrite=False,
    scan_motor=None,
):
    """Process one scan, or a series of scans over the energy, and write the results.

    Loads the scan, removes the background, computes the maps, and writes the background
    subtracted data (.dar5), the maps (_maps.h5) and a quick-look figure (.png). A scan
    that fails leaves a .failed file with the error, so that it is not tried again.

    Args:
        h5file (:obj:`str`): Absolute path to the h5 file of the dataset.
        scan_id (:obj:`str` or :obj:`list` of :obj:`str`): The scan id, e.g "1.1", or the
            scan ids of a series, see energy_series(). A series is loaded as one data set
            with scan_motor as its last motor, and its files are named
            <dataset>_energy_<first scan>-<last scan>.
        raw_dir (:obj:`str`): The RAW_DATA folder.
        processed_dir (:obj:`str`): The PROCESSED_DATA folder.
        roi (:obj:`tuple` of :obj:`int`): (row_min, row_max, column_min, column_max) of the
            detector region to load. Defaults to None, in which case all of it is loaded.
        snr (:obj:`float`): Noise threshold of the background removal, see remove_background().
        save_dar5 (:obj:`bool`): Write the background subtracted data. The file is as large
            as the raw scan. Defaults to True.
        overwrite (:obj:`bool`): Process the scan again when its results exist. Defaults to False.
        scan_motor (:obj:`str`): Path in the scan entries to the motor that changes between
            the scans of a series. Only used when scan_id is a list.

    Returns:
        :obj:`str`: "done", "failed" or "skipped".
    """
    series = not isinstance(scan_id, str)
    if series:
        scan_id = list(scan_id)
        name = f"energy_{scan_id[0]}-{scan_id[-1]}"
    else:
        name = scan_id
    base = output_base(h5file, name, raw_dir, processed_dir)
    dataset = os.path.splitext(os.path.basename(h5file))[0]
    if not overwrite and (
        os.path.exists(base + ".png") or os.path.exists(base + ".failed")
    ):
        return "skipped"

    os.makedirs(os.path.dirname(base), exist_ok=True)
    for extension in (".dar5", "_maps.h5", ".png", ".failed"):
        if os.path.exists(base + extension):
            os.remove(base + extension)

    start = time.time()
    row = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": dataset,
        "scan": name,
    }
    try:
        dset = darling.DataSet(
            h5file,
            scan_id=scan_id,
            scan_motor=scan_motor if series else None,
            roi=roi,
            verbose=False,
        )
        kind = scan_kind(dset.scan_params)
        command = dset.scan_params.get("scan_command", "")
        row.update(
            kind=kind, command=command, shape="x".join(map(str, dset.data.shape))
        )
        log(f"{dataset} {name}: {kind}, {command}")

        if kind != "frames":
            remove_background(dset, snr)
        maps = compute_maps(dset)
        summary = summarise(dset, maps)

        if save_dar5:
            dset.save(base + ".dar5")
        save_maps(base + "_maps.h5", maps, dset, summary)
        overview_figure(base + ".png", dset, maps, f"{dataset}  {name}  {command}")

        row.update(status="done", pixels=summary["pixels"])
        message = f"{dataset} {name}: {summary['pixels']} pixels with signal"
        if "centre" in summary:
            row.update(
                centre=_numbers(summary["centre"], 7),
                fwhm=_numbers(summary["fwhm"], 3),
                at_edge=_numbers(summary["at_edge"], 2),
            )
            names = ", ".join(motor_labels(dset))
            message += (
                f" | {names}: centre {row['centre']}, fwhm {row['fwhm']}, "
                f"counts at the ends of the range relative to the maximum {row['at_edge']}"
            )
            if max(summary["at_edge"]) > EDGE_WARNING:
                message += "  <-- the scan range cuts the peak"
        log(message)
        status = "done"

    except Exception as error:
        with open(base + ".failed", "w") as f:
            f.write(traceback.format_exc())
        row.update(status=f"failed: {type(error).__name__}: {error}")
        log(f"{dataset} {name}: failed, {type(error).__name__}: {error}")
        status = "failed"

    row["seconds"] = f"{time.time() - start:.0f}"
    append_summary(processed_dir, row)
    return status


def process_all(
    raw_dir,
    processed_dir,
    roi=None,
    snr=4.0,
    save_dar5=True,
    overwrite=False,
    finished_only=True,
    select=None,
    dry_run=False,
    series=True,
    ignore=None,
):
    """Process every scan under the raw data folder that has no results yet.

    Args:
        raw_dir (:obj:`str`): The RAW_DATA folder of the session, or a sample folder in it.
        processed_dir (:obj:`str`): The folder to write to. The results of a dataset go to
            the same path below it as the dataset has below raw_dir.
        roi (:obj:`tuple` of :obj:`int`): Detector region to load, see process_scan().
        snr (:obj:`float`): Noise threshold of the background removal.
        save_dar5 (:obj:`bool`): Write the background subtracted data of each scan.
        overwrite (:obj:`bool`): Process scans again that already have results.
        finished_only (:obj:`bool`): Leave scans that the beamline has not closed yet.
            Defaults to True.
        select (:obj:`str`): Only datasets with this text in their path are processed.
            Defaults to None, in which case all datasets are processed.
        dry_run (:obj:`bool`): Only list what would be processed. Defaults to False.
        series (:obj:`bool`): When all the scans of a dataset have finished and they repeat
            one scan at a series of energies, also process them together for a strain map,
            see energy_series(). Defaults to True.
        ignore (:obj:`set`): (h5file, scan_id) pairs that are left alone. Defaults to None.

    Returns:
        :obj:`dict`: The number of scans that were "done", "failed", "skipped" and "waiting".
    """
    counts = {"done": 0, "failed": 0, "skipped": 0, "waiting": 0}
    ignore = set() if ignore is None else ignore
    for h5file in master_files(raw_dir):
        if select is not None and select not in h5file:
            continue
        running = 0
        for scan_id in scan_ids(h5file):
            if (h5file, scan_id) in ignore:
                continue
            base = output_base(h5file, scan_id, raw_dir, processed_dir)
            exists = os.path.exists(base + ".png") or os.path.exists(base + ".failed")
            if exists and not overwrite:
                counts["skipped"] += 1
                continue
            if finished_only and not is_finished(h5file, scan_id):
                counts["waiting"] += 1
                running += 1
                continue
            if dry_run:
                log(f"would process {h5file} {scan_id} -> {base}")
                counts["done"] += 1
                continue
            status = process_scan(
                h5file, scan_id, raw_dir, processed_dir, roi, snr, save_dar5, overwrite
            )
            counts[status] += 1

        if not series or running or dry_run:
            continue
        members, scan_motor = energy_series(h5file)
        if members is None or any((h5file, m) in ignore for m in members):
            continue
        status = process_scan(
            h5file,
            members,
            raw_dir,
            processed_dir,
            roi,
            snr,
            save_dar5,
            overwrite,
            scan_motor,
        )
        if status != "skipped":
            counts[status] += 1
    return counts
