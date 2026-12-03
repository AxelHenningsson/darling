# APS 20-ID batch analysis

Batch scripts that take scans collected at APS 20-ID from raw files to maps, using darling.
Each script handles one type of scan:

| Script | Scan | Motors |
|---|---|---|
| `rocking.py` | 1D rocking | `samRx` |
| `mosa.py` | 2D mosaicity | `samRx`, `samRz` |
| `strain.py` | 2D theta-2theta strain | `samRx`, `obrx` |
| `strain_mosa.py` | 3D strain-mosaicity | `samRx`, `samRz`, `obrx` |

All of them run the same chain, implemented in `pipeline.py`:

1. load the scan (optionally only a detector roi)
2. subtract the background and threshold the noise
3. centre of mass and covariance of each pixel over the scanned motors
4. peak segmentation of each pixel (the `k` strongest peaks)
5. optional Gaussian fit of each pixel (1D and 2D scans)
6. save the cleaned data, the maps and an overview figure

## Running

Open a script, set the parameters in the block at the top, and run it (from an IDE or with
`python mosa.py`) in the conda environment that has darling installed. The scripts import
`pipeline.py`, so keep them in the same folder.

```python
DATA_DIR = "/home/s20a/cretton_dec26/gh2/SAMPLE"
SCAN_IDS = ["530-560"]
OUT_DIR = "/home/s20a/cretton_dec26/analysis/mosa"
MOTORS = None
ROI = None
BACKGROUND = "auto"
SNR = (5.0, 3.0)
K = 3
FIT = True
MIN_INTENSITY = 0.0
OVERWRITE = False
```

- `DATA_DIR` is the folder that holds the scan files of one sample.
- `SCAN_IDS` lists the scans to process, one after the other. A scan is the number of its
  file, `"522"`. A scan that is spread over several files (one rocking scan file per step of
  the other motors) is given as the range of its file numbers, `"530-560"`, or as a list,
  `"530,533,536"`. Dark files inside a range are skipped.
- `ROI = (row_min, row_max, column_min, column_max)` loads only a part of the detector. A full
  gh2 frame is 3000 x 4096 pixels, so use it for the 3D scans.
- `OUT_DIR` is where the results are written.
- `OVERWRITE = True` replaces results that already exist.

## Scanned motors

The scanned motors are found from the data. The reader looks through the motor positions
stored in the files and keeps the ones that move. The fly-scanned motor uses the nominal
positions in `exchange/theta`, the stepped motors use their readbacks. Motors that move
together (e.g several axes of the objective hexapod) are treated as one scan dimension. The
log prints what was found:

```
loaded flyscan samRx -1 3.88 62 samRz -1.46 1.90 43 (inferred)
scanned motors: ['instrument/SMS/E/HR/samRx', 'instrument/SMS/E/HR/samRz']
```

If the wrong motors are picked, name them with `MOTORS = ["samRx", "samRz"]` (short names
or h5 paths), this also sets the order of the motor dimensions.

For the strain scans the scattering angle is `obrx`, the 2theta of the objective
(`STRAIN_MOTOR = "obrx"`). With `STRAIN_MOTOR = "auto"` the scanned motor that is not on the
sample stage is used instead. Set `STRAIN_MOTOR_SCALE` if one unit of the motor is not one
degree of 2theta.

`DetX`, `DetY` and `DetZ` are the positions of the 3DXRD detector, not of the detector that
the scan was collected with.

## Strain

`strain.py` and `strain_mosa.py` compute the strain from the shift of the scattering angle
(the centre of mass of `obrx`), using Braggs law at a fixed wavelength:

    delta 2theta = -2 * strain * tan(theta)

The Bragg angle theta is computed from the material and the reflection, set as `UNIT_CELL`
and `HKL` at the top of the script, and the x-ray energy stored in the scan file (`ENERGY`
overrides it). The log prints the values that are used:

```
reflection (1, 1, 0): d = 2.02692 A, energy = 41.9923 keV, theta = 4.1767 deg, 2theta = 8.3535 deg
```

The strain is relative: the shift in 2theta is taken from the median over the sample.

**Gradient over the detector.** A linear ramp along the rows and columns of the `obrx` map is
removed before the strain is computed. `CORRECT_GRADIENT` takes `True` (fit the ramp over the
pixels that hold signal and remove it), `False` (leave it in) or fixed values
`(per row, per column)`. A fitted ramp also removes a real strain gradient over the field of
view. To keep that, fit the ramp on a reference scan (e.g an undeformed crystal), read the
values from the log and enter them as fixed values for the other scans.

**Coupling between theta and 2theta.** A strain moves the Bragg angle by
`delta theta = -strain * tan(theta)`, half of what it moves 2theta. The centre of mass of the
rocking angle (`ROCKING_MOTOR = "samRx"`) therefore holds the lattice rotation plus half of the
shift in 2theta. That half is subtracted to give the `lattice_rotation` map, which is also what
the rgb mosaicity map of `strain_mosa.py` is built from.

`ROCKING_PER_TWO_THETA = 0.5` is the factor from Braggs law. Use `-0.5` if `samRx` and `obrx`
turn in opposite directions, and `0` to switch the correction off. As a check the log prints
the slope that is measured between the two maps, it is 0.5 (or -0.5) when the variations over
the sample are all strain and 0 when they are all lattice rotation.

## Background

`BACKGROUND` selects how the background is removed:

- `dark`: the mean and standard deviation of the dark frames. The darks are in the same
  folder as the scan and numbered in sequence with it: `data_dark_before_001167.h5`,
  `data_001168.h5`, `data_dark_after_001169.h5`. For a scan over several files the darks
  next to each of its files are all used.
- `estimate`: estimated from the scan itself (`darling.properties.estimate_white_noise`),
  this needs the diffraction signal to be sparse.
- `auto` (default): `dark` when dark files exist, else `estimate`.
- `none`: the data is left as it is, e.g for the photon counting lambda detector.

Readouts below the signal to noise thresholds (`SNR = (primary, secondary)`, default 5 and 3)
are set to zero, then the mean background is subtracted.

## Output

For each scan three files are written, named `<sample>_<scan id>`:

- `.dar5`: the background subtracted data and the motor grid. Load it back with
  `dset = darling.DataSet("/path/to/file.dar5")`, then `dset.data` and `dset.motors`.
- `_maps.h5`: the maps, all with the detector shape as leading shape.
  - `intensity`: summed intensity
  - `mask`: pixels that hold signal
  - `com`: centre of mass position of each scanned motor, shape (rows, columns, motors)
  - `covariance`, `fwhm`
  - `peaks/<feature>`: features of the `k` strongest peaks, see `darling.properties.peaks`
  - `fit`: Gaussian fit parameters, named in the `fit_parameters` attribute
  - `mosa_rgb`, `mosa_colorkey`: the rgb mosaicity map and its colour key (mosa scans)
  - `relative_strain`: relative strain map (strain scans), and
    `relative_strain_uncorrected` without the gradient correction
  - `delta_two_theta`, `com_strain_motor_corrected`: the shift in 2theta and the corrected
    centre of mass map of the strain motor (strain scans)
  - `lattice_rotation`: the rocking angle without the part that the strain moves it by
    (strain scans)
  - `motors`, and the scan parameters and the script parameters as attributes
- `.png`: an overview figure of the main maps.

## Gaussian fits

`FIT = True` fits a Gaussian to each pixel that holds signal: a 1D Gaussian with a linear
background for rocking scans and a 2D Gaussian for 2D scans. There is no fit for 3D scans.

The 1D fit takes seconds. The time of the 2D fit grows quickly with the number of scan points.
Measured on 10 cores it is about 2 minutes for the full gh2 detector on a 13 x 11 scan, and
about 2 hours on a 62 x 43 scan. Set a `ROI` for large scans.

## Trying it without beamtime data

`make_test_data.py` writes four small scans in the 20-ID file layout from the example data
that ships with darling, and prints the scan id of each:

```bash
python make_test_data.py /tmp/aps_test_data
```

Then point `DATA_DIR` of a script at one of the folders it wrote, e.g
`/tmp/aps_test_data/mosa` with `SCAN_IDS = ["100-226"]`.
