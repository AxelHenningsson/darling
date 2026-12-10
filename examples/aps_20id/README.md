# APS 20-ID batch analysis

Batch scripts that take scans collected at APS 20-ID from raw files to maps, using darling.
Each script handles one type of scan:

| Script | Scan | Motors |
|---|---|---|
| `rocking.py` | 1D rocking | `samRx` |
| `weak_rocking.py` | 1D rocking with a very weak signal | `samRx` (or `samRz`) |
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
sample stage is used instead. `STRAIN_MOTOR_SCALE` is the degrees of 2theta per unit of the
motor. It is `-1` for `obrx`, which is negative for a positive scattering angle
(2theta = -obrx): a larger `obrx` is a smaller 2theta and a larger lattice spacing.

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

A step of a strain-mosaicity scan holds one file for each position of the slow sample
rotation, here 3 positions of `samRz` with a sweep of `samRx` in each file, with one dark file
before the first and one after the last of them:

```
SAMPLE_tth00_dark_before_004516.h5
SAMPLE_tth00_004517.h5
SAMPLE_tth00_004518.h5
SAMPLE_tth00_004519.h5
SAMPLE_tth00_dark_after_004520.h5
SAMPLE_tth01_dark_before_004521.h5
...
```

`SCAN_IDS = ["SAMPLE_tth*"]` takes the files of all the steps as one scan, the dark files are
found by their numbers. The 2theta of each file is read from `instrument/DMS/Zonda/rx`
(`obrx`). If each step is written to its own folder, `DATA_DIR` can be a pattern that matches
all of the folders, `".../gh2/SAMPLE_tth*"`, with `SCAN_IDS = ["all"]`.

**Gradient over the detector.** A linear ramp along the rows and columns of the `obrx` map can
be removed before the strain is computed. `CORRECT_GRADIENT` takes `False` (leave it in, the
default), `True` (fit the ramp over the pixels that hold signal and remove it) or fixed values
`(per row, per column)`. The false gradient along the rows that comes from the image moving
with 2theta is removed by `ALIGN_STEPS` (below), and no ramp is needed on top of it: on
grain 707 a fitted ramp put a gradient of about 1e-4 back in, from the rim of the grain. A
fitted ramp also removes a real strain gradient over the field of view. To keep that, fit the
ramp on a reference scan (e.g an undeformed crystal), read the values from the log and enter
them as fixed values for the other scans.

**Coupling between theta and 2theta.** A strain moves the Bragg angle by
`delta theta = -strain * tan(theta)`, half of what it moves 2theta. The centre of mass of the
rocking angle (`ROCKING_MOTOR = "samRx"`) therefore holds the lattice rotation plus half of the
shift in 2theta. That half is subtracted to give the `lattice_rotation` map, which is also what
the rgb mosaicity map of `strain_mosa.py` is built from.

`ROCKING_PER_TWO_THETA` is the factor from Braggs law, `0.5`, or `-0.5` when the rocking motor
turns against the scattering angle as `samRx` does at 20-ID (the default). `0` switches the
correction off. As a check the log prints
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

### Row offsets, noise pixels and image shifts

- `STRIPES = True` removes the offset of each detector row in each frame before the noise is
  thresholded. The rows of the gh2 camera shift up and down together from frame to frame
  (about 25 counts rms). The offset is the median of the row, so the signal must fill less
  than half of the width that is loaded: keep the `ROI` a few times wider than the grain.
- `MIN_REGION = 50` leaves out pixels with signal that hang together in a region of fewer
  than 50 pixels, e.g single pixels of noise away from the grain.
- `ALIGN_STEPS` (`strain.py` and `strain_mosa.py`): when the objective moves to a new 2theta
  the image of the sample moves along the rows of the detector, by about 14 pixels per
  0.003 degree step. A pixel then sees a different part of the sample at each 2theta, which
  shows as a false strain gradient along the rows (about 6e-4 over grain 707) and too narrow
  2theta widths. The frames of each step are moved back by the shift of its image. The shifts
  are printed in the log and saved as `step_shifts` in the maps file.
  - `(-4650, 0)`: a fixed shift (rows, columns) in pixels per degree of 2theta, nothing is
    measured. The shift is a property of the instrument: -4650 rows per degree was measured
    on the structure inside grain 707 (gh2 frames of 2048 x 1500 pixels). With it the strain
    inside that grain has no gradient along the rows left (below 1e-5).
  - `"line"`: one shift per degree is fitted to all the 2theta steps together, as the slope
    that lines up the image of each step (summed over the sample rotations) with the
    brightest step, and the steps are moved by it. The log prints the slope, in the form to
    paste as a fixed shift for other scans (-4667 rows per degree on grain 707).
  - `True`: each step is moved by its own registered shift, weak steps take the shift of the
    nearest step that could be registered.
  - `False`: the frames are left as they are.

  The steps are registered on the fine structure inside the sample, not on its outline: the
  image is divided by a smoothed copy of itself and a quarter of the height and a tenth of
  the width of the sample are left out at its edges. The outline is blurred and which part of
  it diffracts changes with 2theta, on grain 707 it moves by -3800 rows per degree only and
  leaves a gradient of 8e-5 inside the grain. A sample that is too small for this is
  registered as a whole image. The rim of the sample in the strain map stays unreliable: a
  few tens of rows at its top and bottom do not hold all the 2theta steps after the shift.

  A real strain gradient along the rows also moves the diffracting part of the sample with
  2theta: `"line"` and `True` take this for a shift of the image and remove it, a fixed shift
  does not.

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

For a scan where it is not clear that anything diffracts, e.g a scan of samRz or samRx over a
weak reflection of a grain: a few counts of signal on a few counts of noise, but spread over
many pixels. Set `DATA_DIR` and `SCAN_IDS` as for `rocking.py` and run it. Nothing is
thresholded. Each frame is cleaned:

1. the mean dark frame is subtracted (`BACKGROUND`)
2. single hot readouts are taken out with a median filter (`MEDIAN`)
3. the median of each detector row is subtracted (`STRIPES`). The rows of the gh2 camera shift
   up and down together from frame to frame, which gives horizontal stripes that are much
   stronger than a weak signal.
4. the frame is binned (`BINNING`) and smoothed with a Gaussian (`SMOOTH`), which takes away
   the noise of the single pixels and keeps what is larger

Then the part that is the same in all the frames (the median frame of the scan) is subtracted
and the rest is divided by the noise, which is measured as the scatter of each pixel over the
scan. The result is the significance of each frame in units of sigma: what changes over the
scan, compared to the noise.

It writes to `OUT_DIR`:

| File | What it shows |
|---|---|
| `<name>_frames.png` | the significance images of the 12 frames around the strongest one. Look at this first: a reflection is a patch that comes, moves over the detector and goes. |
| `<name>_metrics.png` | each metric over the scan, with the frames that stand out in red |
| `<name>_signal.png` | the place of the maximum of each smoothed frame, the significance against the scan and the detector row (column), the highest significance of all the frames |
| `<name>_signal.txt` | the summary and the values of each frame |
| `<name>_signal.h5` | the metrics and the images |

### Metrics

A frame stands out in a metric when it is more than `DETECTION` (5) times the scatter between
the frames away from the median frame. Metrics of the same kind count once. Frames that stand
out in several kinds of metrics, or next to each other, are reported as signal.

| Metric | What it finds |
|---|---|
| area above 3 sigma | the number of pixels above `LEVEL`. For a weak and wide signal this and the next two are by far the best. |
| largest connected area | the largest patch of pixels above `LEVEL` that hang together |
| intensity of the largest connected area | the summed significance of that patch. Its centre is given in the log for the frames that stand out, to follow a signal that moves. |
| spread and skewness of the frame | a signal in a part of the frame widens the distribution of its values and gives it a tail |
| gradient of the frame | a signal adds edges |
| most significant pixel | its value, and how far it moves to the next frame (in noise it is anywhere, a signal keeps it in place) |
| place of the maximum | of the smoothed frame as it is, with the static part. Useful when the static part has a clear maximum that a signal can beat. |
| correlation with the frame before | noise is not alike in two frames, a signal that stays is |

### Settings

- `SMOOTH` matters most. With one frame at each motor position the weak reflections of the
  grains (a patch of some hundred pixels) need 20 to 40 pixels, with 10 frames at each
  position 10 is enough and gives a sharper image.
- `FRAMES = 3` averages neighbouring frames of the scan, for a signal that stays over
  several steps.
- `LEVEL = 4` counts less noise in the area metrics.
- `STRIPES = False` when the signal fills more than half of the width of the detector, the
  row medians would then take it away.
- `COMPONENTS` removes the strongest patterns that change over the scan (principal
  components) after the static part, for a background that changes shape. Start with 0.

### Several frames at each position

When several frames are taken at each motor position, they are summed by the reader (see
above) and the log says `summed 10 frames at each motor position`. Check that this number is
what was collected.

## Rocking curve maps of a weak signal (`weak_rocking.py`)

`rocking.py` thresholds each readout against the noise of a single pixel, which leaves
nothing when the signal is a few counts on a few counts of noise. `weak_rocking.py` first
cleans and smooths the frames as `frame_signal.py` does (dark, hot readouts, the offsets of
the detector rows, binning and a Gaussian of `SMOOTH` pixels), so the maps have a resolution
of about `SMOOTH` pixels but a noise that is low enough to see the signal. For each pixel of
the smoothed frames the background is its median over the scan and the noise is its scatter
over the scan, so the signal must be there in less than half of the frames.

A readout (a pixel in a frame) is kept as signal when it is more than `SNR` (3) times the
noise above the background, and when it hangs together with other such readouts, over the
detector and over neighbouring frames, in a group of at least `MIN_SIZE` detector pixels.
Noise also gives readouts above the threshold, but only in small groups. The log says how
many groups there are and how many are kept:

```
836 groups of readouts above 3 sigma, the largest of 37280 pixels, 6 of at least 6283 pixels are kept
4.7 % of the detector holds signal
rocking curve of the pixels with signal: peak at samRz = 1.827
  FWHM of the Gaussian fit 0.04969 (motor step 0.02)
```

It writes `<name>_weak.png` (summed intensity, centre of mass, FWHM and the highest readout
in sigma of each pixel), `<name>_weak_curve.png` (the rocking curve of the grain: the frames
summed over the pixels with signal, with a Gaussian fit), `<name>_weak_frames.png` (the
frames around the peak in units of the noise) and `<name>_weak_maps.h5`.

- `SMOOTH`: 20 to 40 with one frame at each motor position, 10 with 10 frames at each
  position. It sets the resolution of the maps.
- `FRAMES = 3` averages neighbouring frames, when the rocking curve is several steps wide.
- If noise is left in the maps raise `SNR` or `MIN_SIZE`, if the signal is cut lower them.
- The width of the rocking curve of a pixel can only be measured when the motor step is
  smaller than it. With a coarse step the centre of mass map and the rocking curve of the
  grain are what the scan gives.
