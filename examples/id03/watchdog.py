"""Process the scans of an ESRF ID03 session as they are collected.

Set the parameters below and leave the script running during the beamtime. It looks for new
scans under RAW_DIR every POLL seconds, and processes each scan once the beamline has closed
it. The results are the same as those of process.py, written to the same path under
PROCESSED_DIR:

    <dataset>_<scan>.dar5      background subtracted data, load with darling.DataSet(path)
    <dataset>_<scan>_maps.h5   intensity, centre of mass, covariance and fwhm maps
    <dataset>_<scan>.png       quick-look figure

A line per scan is printed and added to PROCESSED_DIR/summary.csv, with the centre and the
width of the peak in each motor and a warning when the scan range cuts the peak. Stop the
script with ctrl-c. It can be started again at any time: scans with results are left alone.
"""

import time

import pipeline

# =============================================================================================
# Parameters
# =============================================================================================

# the RAW_DATA folder of the session, or a sample or dataset folder in it
RAW_DIR = "/data/visitor/PROPOSAL/id03/SESSION/RAW_DATA"

# folder to write the results to. Each dataset gets the same path below this folder as it has
# below RAW_DIR. When RAW_DIR is a sample folder, give the matching folder here.
PROCESSED_DIR = "/data/visitor/PROPOSAL/id03/SESSION/PROCESSED_DATA"

# only process datasets with this text in their path, e.g a sample name. None processes all.
SELECT = None

# detector region to load, (row_min, row_max, column_min, column_max). None loads all of it.
ROI = None

# counts below mean + SNR * noise of each pixel are removed. The mean and the noise of a pixel
# are estimated from its own readouts over the scan, so its signal must be sparse.
SNR = 4.0

# write the background subtracted data of each scan. The file is as large as the raw scan.
SAVE_DAR5 = True

# when the scans of a dataset repeat one scan at a series of energies, also process them
# together for a strain map once all of them have finished
ENERGY_SERIES = True

# seconds between two looks for new scans
POLL = 15

# stop at this time, "YYYY-MM-DD HH:MM" in the time of the computer. None runs until stopped.
STOP_AT = None

# leave the scans that exist when the script starts, and only process the ones that follow
SKIP_EXISTING = False

# =============================================================================================


def main():
    """Look for finished scans and process them until stopped."""
    stop = time.mktime(time.strptime(STOP_AT, "%Y-%m-%d %H:%M")) if STOP_AT else None
    pipeline.log(f"watching {RAW_DIR}")
    pipeline.log(f"writing to {PROCESSED_DIR}")

    ignore = set()
    if SKIP_EXISTING:
        for h5file in pipeline.master_files(RAW_DIR):
            ignore.update((h5file, scan_id) for scan_id in pipeline.scan_ids(h5file))
        pipeline.log(f"leaving the {len(ignore)} scans that exist already")

    waiting = None
    while stop is None or time.time() < stop:
        counts = pipeline.process_all(
            RAW_DIR,
            PROCESSED_DIR,
            roi=ROI,
            snr=SNR,
            save_dar5=SAVE_DAR5,
            select=SELECT,
            series=ENERGY_SERIES,
            ignore=ignore,
        )
        if counts["waiting"] != waiting:
            waiting = counts["waiting"]
            pipeline.log(
                f"{waiting} scan(s) running" if waiting else "waiting for scans"
            )
        time.sleep(POLL)
    pipeline.log("stop time reached")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pipeline.log("stopped")
