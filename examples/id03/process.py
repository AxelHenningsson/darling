"""Batch analysis of the scans of an ESRF ID03 session.

Set the parameters below and run the script. Every scan under RAW_DIR that has no results
yet is processed, and for each one it writes to the same path under PROCESSED_DIR:

    <dataset>_<scan>.dar5      background subtracted data, load with darling.DataSet(path)
    <dataset>_<scan>_maps.h5   intensity, centre of mass, covariance and fwhm maps
    <dataset>_<scan>.png       quick-look figure

and adds a line to PROCESSED_DIR/summary.csv. The type of each scan (frames without motors,
rocking scan, mosa scan) is read from the scan command that the beamline stores with it.
"""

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
# together for a strain map
ENERGY_SERIES = True

# process scans again that already have results
OVERWRITE = False

# leave scans that the beamline has not closed yet (no end time in the scan entry)
FINISHED_ONLY = True

# only list the scans that would be processed
DRY_RUN = False

# =============================================================================================

if __name__ == "__main__":
    counts = pipeline.process_all(
        RAW_DIR,
        PROCESSED_DIR,
        roi=ROI,
        snr=SNR,
        save_dar5=SAVE_DAR5,
        overwrite=OVERWRITE,
        finished_only=FINISHED_ONLY,
        select=SELECT,
        dry_run=DRY_RUN,
        series=ENERGY_SERIES,
    )
    pipeline.log(
        f"{counts['done']} processed, {counts['failed']} failed, "
        f"{counts['skipped']} already done, {counts['waiting']} not finished"
    )
