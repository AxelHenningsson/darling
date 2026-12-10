"""Write small test scans in the APS 20-ID file layout, to try the scripts without beamtime data.

    python make_test_data.py /tmp/aps_test_data

The intensities are taken from the example data sets that ship with darling (collected at ESRF
ID03) and are written as 20-ID style files: one fly scan in samRx per file, with a dark_before and
a dark_after file numbered directly before and after it. The motor positions are those of the ID03 scans, the values carry no meaning
for 20-ID. Four samples are written:

    rocking/       scan 100          1D,  samRx
    mosa/          scans 100-...     2D,  samRx (fly) and samRz (one file per step)
    strain/        scans strain_tth*       2D,  samRx (fly) and obrx (one file per step,
                                           named strain_tth00, strain_tth01, ...)
    strain_mosa/   scans strain_mosa_tth*  3D,  samRx (fly), samRz and obrx (one file per step)
"""

import os
import sys

import h5py
import numpy as np

import darling

SAMPLE_STAGE = "instrument/SMS/E/HR"
OBJECTIVE = "instrument/DMS/Zonda"
NUMBER_OF_DARK_FRAMES = 10


def write_file(path, data, dark, stepped=None, theta=None):
    """Write one h5 file in the 20-ID layout.

    Args:
        path (str): The file to write.
        data (numpy.ndarray): Image stack of shape (frames, rows, columns).
        dark (bool): Write a dark file, with the frames stored as dark data.
        stepped (dict): The h5 paths and values of the motors that are static in this file.
        theta (numpy.ndarray): Nominal samRx positions of the frames.
    """
    n = data.shape[0]
    empty = np.zeros((1, *data.shape[1:]), dtype=data.dtype)
    stepped = stepped or {}
    with h5py.File(path, "w") as f:
        f["exchange/data"] = empty if dark else data
        f["exchange/data_dark"] = data if dark else empty
        f["exchange/data_white"] = empty
        if theta is not None:
            f["exchange/theta"] = theta
            # the readback of a fly scanned motor lags and is uneven
            readback = (
                theta + 0.3 * np.abs(np.diff(theta)).mean() * np.tile([1, -1], n)[:n]
            )
            f[f"{SAMPLE_STAGE}/samRx"] = readback
        for name in ["samX", "samY", "samZ", "samRx", "samRy", "samRz"]:
            path_in_file = f"{SAMPLE_STAGE}/{name}"
            if path_in_file not in f:
                f[path_in_file] = np.full(n, stepped.get(path_in_file, 0.0))
        for name in ["x", "y", "z", "rx", "ry", "rz"]:
            path_in_file = f"{OBJECTIVE}/{name}"
            f[path_in_file] = np.full(n, stepped.get(path_in_file, 0.0))
        f["instrument/HRM/Energy"] = np.array([41.9923])
        f["instrument/StorageRing/SRCurrent"] = np.full(n, 150.0)
        f["NDArray/NDArrayTimeStamp"] = 0.5 * np.arange(n, dtype=float)


def write_scan(
    directory, sample, data, fly, stepped_paths, stepped_values, rng, tth=None
):
    """Write a scan as one fly scan file per step of the stepped motors.

    Args:
        directory (str): The folder to write the sample folder in.
        sample (str): Name of the sample.
        data (numpy.ndarray): Data of shape (rows, columns, fly steps, *steps of stepped motors).
        fly (numpy.ndarray): The positions of the fly scanned motor.
        stepped_paths (list of str): h5 paths of the stepped motors.
        stepped_values (list of numpy.ndarray): The positions of each of the stepped motors.
        rng (numpy.random.Generator): Random number generator for the dark frames.
        tth (int): The index of the stepped motor that is the 2theta. The files are then
            named <sample>_tth00, <sample>_tth01, ... by the step of this motor.

    Returns:
        str: The scan id of the scan.
    """
    folder = os.path.join(directory, sample)
    os.makedirs(folder, exist_ok=True)

    # dark frames with the level and spread of the weakest readouts of each pixel
    flat = np.sort(data.reshape(*data.shape[:2], -1), axis=-1)
    weakest = flat[..., : max(flat.shape[-1] // 4, 2)]
    mean, sigma = weakest.mean(axis=-1), np.clip(weakest.std(axis=-1), 1.0, None)
    shape = (NUMBER_OF_DARK_FRAMES, *data.shape[:2])

    def dark_frames():
        """Synthetic dark frames with the noise of the detector."""
        return np.clip(np.round(rng.normal(mean, sigma, size=shape)), 0, None).astype(
            data.dtype
        )

    number = 100
    first = number
    for index in np.ndindex(*data.shape[3:]):
        stepped = {
            path: values[i]
            for path, values, i in zip(stepped_paths, stepped_values, index)
        }
        frames = np.moveaxis(
            data[(slice(None), slice(None), slice(None), *index)], -1, 0
        )
        name = sample if tth is None else f"{sample}_tth{index[tth]:02d}"
        write_file(
            os.path.join(folder, f"{name}_dark_before_{number - 1:06d}.h5"),
            dark_frames(),
            True,
        )
        write_file(
            os.path.join(folder, f"{name}_{number:06d}.h5"), frames, False, stepped, fly
        )
        write_file(
            os.path.join(folder, f"{name}_dark_after_{number + 1:06d}.h5"),
            dark_frames(),
            True,
        )
        last = number
        number += 3
    scan_id = str(first) if first == last else f"{first}-{last}"
    if tth is not None:
        scan_id = f"{sample}_tth*"
    print(f"{folder:<50} scan id {scan_id:<10} data {data.shape}")
    return scan_id


def main(directory):
    """Write a small set of synthetic APS scans for testing the scripts.

    Args:
        directory (:obj:`str`): Folder to write the scan files to.
    """
    rng = np.random.default_rng(0)

    _, data, motors = darling.io.assets.rocking_scan()
    write_scan(directory, "rocking", data, motors[0], [], [], rng)

    _, data, motors = darling.io.assets.mosaicity_scan()
    write_scan(
        directory,
        "mosa",
        data,
        motors[0, :, 0],
        [f"{SAMPLE_STAGE}/samRz"],
        [motors[1, 0, :]],
        rng,
    )

    # ccmth (the strain axis) and mu at ID03, written as obrx and samRx
    _, data, motors = darling.io.assets.energy_mu_scan()
    data, motors = np.swapaxes(data, 2, 3), np.swapaxes(motors[::-1], 1, 2)
    write_scan(
        directory,
        "strain",
        data,
        motors[0, :, 0],
        [f"{OBJECTIVE}/rx"],
        [motors[1, 0, :]],
        rng,
        tth=0,
    )

    # mu, chi and ccmth at ID03, written as samRx, samRz and obrx
    _, data, motors = darling.io.assets.energy_mosa_scan()
    write_scan(
        directory,
        "strain_mosa",
        data,
        motors[0, :, 0, 0],
        [f"{SAMPLE_STAGE}/samRz", f"{OBJECTIVE}/rx"],
        [motors[1, 0, :, 0], motors[2, 0, 0, :]],
        rng,
        tth=1,
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
