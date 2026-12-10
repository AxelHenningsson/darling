# ESRF ID03: batch and on-the-fly analysis

Scripts that turn the scans of an ID03 session into background subtracted data, maps and a
quick-look figure, either in one go (`process.py`) or while the data is being collected
(`watchdog.py`). Set the parameters at the top of a script and run it.

| Script | Use |
|---|---|
| `process.py` | Process every scan of a session, a sample or a dataset that has no results yet |
| `watchdog.py` | Keep looking for new scans and process each one when it has finished |
| `make_test_data.py` | Build a small session from the example data of darling, to try the scripts |
| `pipeline.py` | The functions behind the scripts |

## Folders

The scripts read the layout of an ESRF session,

    RAW_DATA/<sample>/<sample>_<dataset>/<sample>_<dataset>.h5

and write to the same path under the processed data folder, one set of files per scan:

    PROCESSED_DATA/<sample>/<sample>_<dataset>/<sample>_<dataset>_<scan>.dar5
    PROCESSED_DATA/<sample>/<sample>_<dataset>/<sample>_<dataset>_<scan>_maps.h5
    PROCESSED_DATA/<sample>/<sample>_<dataset>/<sample>_<dataset>_<scan>.png
    PROCESSED_DATA/summary.csv

| File | Content |
|---|---|
| `.dar5` | The background subtracted data, with motors and scan parameters. Load it with `darling.DataSet(path)`. It is as large as the raw scan; set `SAVE_DAR5 = False` to leave it out. |
| `_maps.h5` | `intensity`, and for scans with motors `mean` (centre of mass), `covariance` and `fwhm` per pixel, `strain` when the energy was scanned, plus the `motors` |
| `.png` | Quick-look figure |
| `summary.csv` | One line per scan: type, scan command, shape, centre and width of the peak, and how much of it sits at the ends of the scan range |

## What is done to a scan

1. The type of the scan is read from the scan command that the beamline stores with it: no
   motors (`loopscan`, darks) gives `frames`, one motor gives `rocking`, two motors give `mosa`.
   When one of the motors is the energy motor (`ccmth`) the scan is an `energy` or an
   `energy_rocking` scan.
2. The background of each pixel is estimated from its own readouts over the scan
   (`darling.properties.estimate_white_noise`) and counts below `mean + SNR * noise` are
   removed. The signal of a pixel must be sparse over the scan for this. Scans without motors
   are left as they are.
3. The centre of mass and the covariance of each pixel are computed over the scanned motors
   (`darling.properties.moments`).
4. The data, the maps and the figure are written, and a line is printed and added to
   `summary.csv`. The line is flagged when the counts at an end of the scan range are above
   20 % of the maximum, which means that the range cut the peak.

## Strain from energy scans

At ID03 the strain is measured by changing the energy while the sample and the detector stay
where they are. The lattice spacing that diffracts is then proportional to the wavelength, so

    strain = wavelength / reference wavelength - 1

with the wavelength from `darling.diffraction.ccmth_to_wavelength` and the median of `ccmth`
over the sample as the reference. Two kinds of scans give a `strain` map:

- A scan that has `ccmth` as one of its motors, e.g `fscan2d ccmth ... mu ...`.
- A series of rocking or mosa scans with the energy stepped between the scans. When all the
  scans of a dataset have finished and at least three of them repeat one scan at different
  positions of `ccmth`, they are also loaded as one data set with `ccmth` as its last motor
  and written as `<dataset>_energy_<first scan>-<last scan>` (`.dar5`, `_maps.h5`, `.png`).
  Set `ENERGY_SERIES = False` to leave this out.

A scan that fails leaves a `.failed` file with the error and is not tried again. Delete the
file, or set `OVERWRITE = True` in `process.py`, to process it again.

## During a beamtime

Start `watchdog.py` once, on a machine that sees the session folder. It looks for new scans
every `POLL` seconds and processes a scan as soon as the beamline has closed it (the scan
entry then holds its end time). It can be stopped and started at any time, scans that have
results are left alone. Use `SELECT` to follow one sample, `SKIP_EXISTING` to ignore what
was collected before the script started, and `STOP_AT` to end it at a given time.

`process.py` with `DRY_RUN = True` lists what would be processed without doing anything.

## Trying it without a beamtime

    python make_test_data.py /tmp/id03_test_session

writes a small session from the example data that ships with darling. Point `RAW_DIR` at
`/tmp/id03_test_session/RAW_DATA` and `PROCESSED_DIR` at `/tmp/id03_test_session/PROCESSED_DATA`.
