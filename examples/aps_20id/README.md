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
OUT_DIR = "/home/s20a/cretton_dec26_analysis/analysis/mosa"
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

### Several frames per motor position

To get better statistics several frames can be collected at each motor position. The reader
sums all the frames that share the same motor positions, the log prints how many:

```
summed 5 frames at each motor position
```

Two ways of collecting are understood:

- the scan is repeated: give the files of all the repeats as one scan, `SCAN_IDS = ["522-526"]`
  (for a mosa or strain scan the range simply covers all the files of all the repeats).
- a step scan with several frames at each motor position (the bluesky
  `mpe_step_grid_scan`), in one file or in several. All motors are then stepped and are
  followed by their readbacks, there is no fly motor.

`FRAMES_PER_POSITION = None` finds the number of frames from the motor positions. Set it to
the number if that fails. The dark background is scaled to the number of summed frames, and
16 bit data is stored as 32 bit to hold the sum.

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

The strain is relative: the shift in 2theta is taken from the centre of the scanned 2theta
range (`STRAIN_REFERENCE = "centre"`), so zero strain is the centre of the scan. Use
`"median"` for the median over the sample, or give a position of `obrx`. The strain map and
the centre of mass map of `obrx` are drawn in red and blue around this centre.

**Files.** Each step of 2theta is its own h5 file, named `<dataset>_tth00`, `<dataset>_tth01`
and so on, with a dark file before and after it:

```
SAMPLE_tth00_dark_before_000599.h5
SAMPLE_tth00_000600.h5
SAMPLE_tth00_dark_after_000601.h5
SAMPLE_tth01_dark_before_000602.h5
...
```

`SCAN_IDS = ["SAMPLE_tth*"]` takes the files of all the steps as one scan, the dark files are
found by their numbers. The 2theta of each file is read from `instrument/DMS/Zonda/rx`
(`obrx`). If each step is written to its own folder, `DATA_DIR` can be a pattern that matches
all of the folders, `".../gh2/SAMPLE_tth*"`, with `SCAN_IDS = ["all"]`.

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
- `_scan.png`: the intensity summed over the pixels that hold signal at each position of
  the scan. A curve for a 1D scan, a heat map over the two motors for a 2D scan and three
  heat maps (each summed over one motor) for a 3D scan. The values are saved as
  `scan_intensity` in the maps file.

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

## Resolution function (`resolution.py`)

Run this after the scans are analysed, it reads the `<name>.dar5` and `<name>_maps.h5` files.
For each scan it shifts the curve of every pixel to the fitted centre of its peak and averages
the pixels, which gives the mean profile of a pixel along each scanned motor, centred on zero.
Only pixels with a clean peak are used (`MIN_FIT_QUALITY`, `WIDTH_OUTLIERS`), the figure shows
which ones. It writes `<name>_resolution.png`, `<name>_resolution.h5` and
`<name>_resolution.txt` with the widths (fwhm):

- rolling: run it on a 1D scan of the rolling motor (analysed with `rocking.py`) or on a mosa
  scan.
- rocking and 2theta: run it on a theta-2theta scan analysed with `strain.py` and `FIT = True`.
  The widths are given summed over the other motor and as a cut through the centre (what a 1D
  scan sees), along the long and short axis of the profile, and in reciprocal space relative
  to |q| (across q for the rocking direction, along q for the strain direction).

## Is there any signal? (`frame_signal.py`)

For a scan where it is not clear that anything diffracts (e.g a rocking scan over a weak
reflection), and where the signal may be small and only there in a few frames. Set `DATA_DIR`
and `SCAN_IDS` as for `rocking.py` and run it. Nothing is thresholded. The background is
subtracted from each frame and the frame is divided by the noise of each pixel. The frame is
then searched with small boxes (`BOX_SIZES`, 2, 6 and 20 pixels wide): the sum over a box
adds up a signal that is spread over the box while the noise averages out, so a spot that is
too weak to see in the single pixels still shows. The highest box of a frame, in units of the
noise of the boxes of that frame, is the local significance of the frame.

Noise alone also has a highest box, about 5 to 6 sigma on a large detector. The threshold is
therefore set from the frames of the scan itself, such that a scan of only noise is reported
as signal with a probability of `FALSE_ALARM` (1 %). The log and `<name>_signal.txt` give, for
each box size, the strongest frame, where it is on the detector and the chance that noise
gives a box this high somewhere in the scan:

```
boxes of 6 x 6 pixels
  highest box of a frame, median of the frames   4.02 sigma
  threshold for signal                           7.09 sigma
  strongest frame                                9.72 sigma at samRx = 0.365274, row 62, column 203 (chance that this is noise: 1.2e-06)
  frames with signal                             2
SIGNAL in 2 of the 150 frames, samRx = 0.364275 to 0.365274
```

`<name>_signal.png` shows the highest box of each frame over the scan with the thresholds,
and three images of the box sums: the highest of all the frames (where on the detector
anything happened during the scan), the strongest frame and the mean of all the frames.
`<name>_signal.txt` lists the highest box and its place for every frame.

### More metrics

Next to the highest box, other metrics are made for each frame and drawn over the scan in
`<name>_metrics.png`, one panel each. A frame stands out in a metric (red) when it is more
than `DETECTION` (5) times the scatter between the frames away from the median frame. The
log lists the frames that stand out and in which metrics. One metric in one frame can be
chance, several metrics in the same frame or in neighbouring frames are reported as signal.

| Metric | What it finds |
|---|---|
| highest box (each box size) | a small spot, see above |
| distance of the highest box | the highest box sits at the same place in most frames and jumps away in a few: something else was stronger there |
| summed intensity | a signal spread over a large part of the detector |
| area above 3 sigma | a larger bright area than in the other frames (`PIXEL_SNR`), in the frame smoothed with the middle box size |
| spread and skewness of the smoothed frame | a weak signal in a part of the frame widens the distribution of its values and gives it a tail |
| centroid along the rows / columns | where the intensity sits on the detector, a weak signal away from the centre pulls it to its side |
| correlation with the frame before | noise is not alike in two frames, a signal that stays is |

`REMOVE_STATIC = True` (the default) subtracts the mean of all the frames of the scan from
each frame before the metrics are made. What is the same in all the frames (pixels that the
dark frames do not describe, a background that comes with the beam) then no longer wins the
highest box in every frame, and a weaker signal that is only there in a few frames can show.
Set it to False to see the frames as they are: the highest box then stays at the static spot
and the distance metric shows the frames where it leaves it.

Summing over a box is the same as smoothing the frame, the noise of the single pixels
averages out. Set `BOX_SIZES` around the size of the signal that is expected, e.g
`(6, 12, 24)` for a signal of some 10 pixels. The middle size is also used to smooth the
frame for the area, spread, skewness and correlation metrics.

### Notes

- A real signal stays at the same row and column in the frames next to each other, and it
  shows as a spot in the image of the highest of all the frames.
- `FRAMES = 3` (or 5, ...) sums the neighbouring frames before the search. Use it when the
  signal is expected to stay over several steps of the scan, it then shows much better.
- `BACKGROUND = "scan"` takes the background of each pixel as its median over the scan, for
  scans without dark files (e.g the lambda detector). It also removes a background that comes
  with the beam, but a signal that is there in more than half of the frames is removed too.
- Something that is there in all the frames shows in the image of the mean of all the frames
  (with `BACKGROUND = "dark"`), its highest box is given in the log.
- A `ROI` makes the search faster and lowers the threshold a little, but it is not needed.
