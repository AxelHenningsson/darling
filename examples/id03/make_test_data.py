"""Build a small ESRF style session from the example data that ships with darling.

Run the script with a folder as argument, it writes

    <folder>/RAW_DATA/<sample>/<sample>_<dataset>/<sample>_<dataset>.h5

for a rocking scan, two mosa scans, a series of mosa scans over the energy and an
energy-rocking scan. Point RAW_DIR of process.py or
watchdog.py at <folder>/RAW_DATA to try the scripts without a beamtime.
"""

import os
import shutil
import sys

import darling

# (sample, dataset, folder and file of the example data)
DATASETS = [
    ("sample_a", "rocking", "rocking_scan_id03", "rocking.h5"),
    ("sample_a", "mosa", "mosa_scan_id03", "mosa_scan.h5"),
    ("sample_b", "domains", "domains", "2D_domains.h5"),
    ("sample_b", "energy_mosa", "energy_mosa_scan_id03", "energy_mosa_id03.h5"),
    (
        "sample_b",
        "energy_rocking",
        "ccmth_mu_scan_id03",
        "BiFeO3_energy_rocking_scan_closed_slits.h5",
    ),
]


def main(directory):
    """Copy the example scans into the layout of an ESRF session.

    Args:
        directory (:obj:`str`): Folder to write the session to.

    Returns:
        :obj:`str`: The RAW_DATA folder that was written.
    """
    raw_dir = os.path.join(directory, "RAW_DATA")
    for sample, dataset, folder, name in DATASETS:
        source = os.path.join(darling.io.assets.path(), "example_data", folder, name)
        target = os.path.join(raw_dir, sample, f"{sample}_{dataset}")
        os.makedirs(target, exist_ok=True)
        shutil.copy(source, os.path.join(target, f"{sample}_{dataset}.h5"))
    return raw_dir


if __name__ == "__main__":
    print(main(sys.argv[1] if len(sys.argv) > 1 else "id03_test_session"))
