"""Collection of pre-implemneted h5 readers developed for id03 format.

Readers for the APS 20-ID beamline, where each scan is written to its own h5 file, are found in
APSRockingScan and APSMosaScan.

NOTE: In general the file reader is strongly dependent on data collection scheme and it is therefore the
purpose of darling to allow the user to subclass Reader() and implement their own specific data structure.

Once the reader is implemented in darling format it is possible to interface the DataSet class and use
all features of darling.

"""

import os

import h5py
import numpy as np

import darling


def _ascontiguousarrays(data, motors):
    """Convert data and motors to contiguous arrays.

    Args:
        data (:obj:`numpy.ndarray`): The data array of shape (a,b,m,n) or (a,b,m,n,o) etc...
        motors (:obj:`numpy.ndarray`): The motor array of shape (k,m,n) or (k,m,n,o) etc...

    Returns:
        :obj:`numpy.ndarray`: The data array in contiguous format.
        :obj:`numpy.ndarray`: The motor array in contiguous format.
    """
    data = np.ascontiguousarray(data)
    motors = np.ascontiguousarray(motors)
    return data, motors


class Reader(object):
    """Parent class for readers.

    Args:
        abs_path_to_h5_file (:obj: `str`): Absolute file path to data.

    Attributes:
        abs_path_to_h5_file (:obj: `str`): Absolute file path to data.

    """

    def __init__(self, abs_path_to_h5_file):
        self.abs_path_to_h5_file = abs_path_to_h5_file

    def fetch(self, key):
        """Fetch a value from the h5 file.

        This is usefull to fetch excotic motor values or meta-data that has not yet been implemented
        in the standard darling readers.

        Args:
            key (:obj:`str`): The key to fetch from the h5 file. (full h5 path in the h5 file)
            scan_id (:obj:`str`): The scan id to fetch from. Defaults to None, in which case the scan id
                is taken from the reader.scan_params["scan_id"].

        Returns:
            :obj:`numpy.ndarray`: The value from the h5 file.
        """
        with h5py.File(self.abs_path_to_h5_file) as h5file:
            return h5file[key][...]

    def fetch_scan_motor(self, scan_id, scan_motor):
        """Fetch the value of a motor that is static within a scan but changes between scans.

        This is used by darling.DataSet to stack several scans into a higher dimensional scan.

        Args:
            scan_id (:obj:`str`): The scan id to fetch from.
            scan_motor (:obj:`str`): The path in the h5 file to the motor.

        Returns:
            :obj:`float`: The value of the motor for the given scan id.
        """
        with h5py.File(self.abs_path_to_h5_file) as h5file:
            return h5file[scan_id][scan_motor][()]

    def __call__(self, scan_id, roi=None):
        """Method to read a single 2D scan

        NOTE: This method is meant to be purpose implemented to fit the specific data aqusition
            scheme used.

        Args:
            scan_id (:obj:`str`): scan id to load from, these are internal kayes to diffirentiate
                layers.
            roi (:obj:`tuple` of :obj:`int`): row_min row_max and column_min and column_max,
                defaults to None, in which case all data is loaded. The roi refers to the detector
                dimensions.

        Returns:
            data (:obj:`numpy array`) of shape=(a,b,m,n) and type np.uint16 and motors
            (:obj:`tuple` of :obj:`numpy array`) of shape=(m,) and shape=(n,) and type
            np.float32. a,b are detector dimensions while m,n are scan dimensions over
            which teh motor settings vary.

        """
        pass


class MosaScan(Reader):
    """Load a 2D mosa scan. This is a id03 specific implementation matching a specific beamline mosa scan macro.

    NOTE: This reader was specifically written for data collection at id03. For general purpose reading of data you
    must implement your own reader class. The exact reding of data is strongly dependent on data aqusition scheme and
    data structure implementation.

    Args:
        abs_path_to_h5_file str (:obj:`str`): absolute path to the h5 file with the diffraction images.
    """

    def __init__(
        self,
        abs_path_to_h5_file,
    ):
        self.abs_path_to_h5_file = abs_path_to_h5_file
        self.config = darling.io.metadata.ID03(abs_path_to_h5_file)
        self.scan_params = None

    def __call__(self, scan_id, roi=None):
        """Load a scan

        this loads the mosa data array with shape N,N,m,n where N is the detector dimension and
        m,n are the motor dimensions as ordered in the self.motor_names. You may view the implemented darling readers as example templates for implementing
        your own reader.

        Args:
            scan_id (:obj:`str`):scan id to load from, e.g 1.1, 2.1 etc...
            roi (:obj:`tuple` of :obj:`int`): row_min row_max and column_min and column_max,
                defaults to None, in which case all data is loaded

        Returns:
            data, motors : data of shape=(a,b,m,n) and the
                motor arrays as 2d meshgrids, shape=(k,m,n)
                where k is the number of motors used in the
                scan (typically 1,2 or 3).

        """

        self.scan_params, self.sensors = self.config(scan_id)

        with h5py.File(self.abs_path_to_h5_file, "r") as h5f:
            # Read in motrs
            motors = [
                h5f[scan_id][mn][...].reshape(*self.scan_params["scan_shape"])
                for mn in self.scan_params["motor_names"]
            ]
            motors = np.array(motors).astype(np.float32)

            # read in data and reshape
            if roi:
                r1, r2, c1, c2 = roi
                data = h5f[scan_id][self.scan_params["data_name"]][:, r1:r2, c1:c2]
            else:
                data = h5f[scan_id][self.scan_params["data_name"]][:, :, :]

            data = data.reshape(
                (*self.scan_params["scan_shape"], data.shape[-2], data.shape[-1])
            )
            data = data.swapaxes(0, -2)
            data = data.swapaxes(1, -1)

        # ensure that the data is on a monotonically increasing grid (zigzag scans etc)
        # TODO: this is an inplace-operation, and will produce a temporary copy of the entire dataset....
        s = np.array(
            list(zip(motors[0].flatten(), motors[1].flatten())),
            dtype=[("m1", "f8"), ("m2", "f8")],
        )
        frame_indices = np.argsort(s, order=["m1", "m2"])
        a, b, m, n = data.shape
        data = data.reshape(a, b, m * n)[..., frame_indices].reshape(a, b, m, n)
        motors[0, :] = motors[0, :].flatten()[frame_indices].reshape(m, n)
        motors[1, :] = motors[1, :].flatten()[frame_indices].reshape(m, n)

        return _ascontiguousarrays(data, motors)


class Darks(MosaScan):
    """Load a series of motorless images. This is a id03 specific implementation matching a specific beamline macro.

    Typically used to red dark images collected with a loopscan.

    NOTE: This reader was specifically written for data collection at id03. For general purpose reading of data you
    must implement your own reader class. The exact reding of data is strongly dependent on data aqusition scheme and
    data structure implementation.

    Args:
        abs_path_to_h5_file str (:obj:`str`): absolute path to the h5 file with the diffraction images.
    """

    def __call__(self, scan_id, roi=None):
        """Load a scan

        this loads the static scan data array with shape a,b,m where a,b are the detector dimensions and
        m is the number of (motorless) images. You may view the implemented darling readers as example templates
        for implementing your own reader.

        Args:
            scan_id (:obj:`str`):scan id to load from, e.g 1.1, 2.1 etc...
            roi (:obj:`tuple` of :obj:`int`): row_min row_max and column_min and column_max,
                defaults to None, in which case all data is loaded

        Returns:
            data, motors : data of shape=(a,b,m) and an empty motor array.

        """

        self.scan_params, self.sensors = self.config(scan_id)

        with h5py.File(self.abs_path_to_h5_file, "r") as h5f:
            motors = np.array([], dtype=np.float32)

            if roi:
                r1, r2, c1, c2 = roi
                data = h5f[scan_id][self.scan_params["data_name"]][:, r1:r2, c1:c2]
            else:
                data = h5f[scan_id][self.scan_params["data_name"]][:, :, :]

            data = data.reshape(
                (*self.scan_params["scan_shape"], data.shape[-2], data.shape[-1])
            )
            data = data.swapaxes(0, -2)
            data = data.swapaxes(1, -1)

        return _ascontiguousarrays(data, motors)


class RockingScan(MosaScan):
    """Load a 1D rocking scan. This is a id03 specific implementation matching a specific beamline macro.

    A rocking scan is simply a set of 2D detector images collected at different rocking angles of the goniometer.

    NOTE: This reader was specifically written for data collection at id03. For general purpose reading of data you
    must implement your own reader class. The exact reding of data is strongly dependent on data aqusition scheme and
    data structure implementation.

    Args:
        abs_path_to_h5_file str (:obj:`str`): absolute path to the h5 file with the diffraction images.
    """

    def __call__(self, scan_id, roi=None):
        """Load a scan

        this loads the rocking scan data array with shape a,b,m where a,b are the detector dimensions and
        m is the motor dimensions. You may view the implemented darling readers as example templates
        for implementing your own reader.

        Args:
            scan_id (:obj:`str`):scan id to load from, e.g 1.1, 2.1 etc...
            roi (:obj:`tuple` of :obj:`int`): row_min row_max and column_min and column_max,
                defaults to None, in which case all data is loaded

        Returns:
            data, motors : data of shape=(a,b,m) and the
                motor arrays as an array of shape=(k, n)
                where k is the number of motors used in the
                scan (i.e k=1 for a rocking scan).

        """

        self.scan_params, self.sensors = self.config(scan_id)

        with h5py.File(self.abs_path_to_h5_file, "r") as h5f:
            # Read in motrs
            motors = [
                h5f[scan_id][mn][...].reshape(*self.scan_params["scan_shape"])
                for mn in self.scan_params["motor_names"]
            ]
            motors = np.array(motors).astype(np.float32)

            # read in data and reshape
            if roi:
                r1, r2, c1, c2 = roi
                data = h5f[scan_id][self.scan_params["data_name"]][:, r1:r2, c1:c2]
            else:
                data = h5f[scan_id][self.scan_params["data_name"]][:, :, :]

            data = data.reshape(
                (*self.scan_params["scan_shape"], data.shape[-2], data.shape[-1])
            )
            data = data.swapaxes(0, -2)
            data = data.swapaxes(1, -1)

        # ensure that the data is on a monotonically increasing grid (zigzag scans etc)
        # TODO: this is an inplace-operation, and will produce a temporary copy of the entire dataset....

        # ensure that the data is on a monotonically increasing grid (zigzag scans etc)
        frame_indices = np.argsort(motors[0].flatten())
        a, b, m = data.shape
        data = data[..., frame_indices]
        motors[0, :] = motors[0, frame_indices]

        return _ascontiguousarrays(data, motors)


class APSScan(Reader):
    """Load a scan collected at the APS 20-ID beamline. Parent class of the APS readers.

    At 20-ID each scan is written to its own h5 file, with the images in ``exchange/data`` and
    the nominal positions of the fly-scanned motor in ``exchange/theta``. No scan command is
    stored, instead the scanned motors are found as the motors with a readback that varies from
    frame to frame. The scan id is the number of the scan file, i.e the scan stored in
    ``test_gh2_10000_000522.h5`` has scan id "522". A scan that is spread over several files,
    e.g a fly scan that is repeated at each step of a second motor, is loaded by giving a range
    of file numbers, "522-540", or a comma separated list of file numbers, "522,525,528".

    Several frames can be collected at each motor position to improve the statistics, either
    by repeating the scan (give the files of all the repeats as the scan id, e.g "522-526") or
    by taking several frames at each position within a file. The frames at each position are
    summed, scan_params["frames_per_position"] holds how many frames went into each sum.
    Integer data is promoted to at least 32 bits to hold the sum. Note that dark() gives the
    mean dark of a single frame, to be multiplied by the number of frames per position.

    NOTE: The readback of a fly-scanned motor is polled slower than the frame rate and is
    therefore not reliable. The nominal positions in ``exchange/theta`` are used for this motor.

    Args:
        abs_path_to_data (:obj:`str`): Absolute path to the folder holding the scan files, or to
            one of the scan files in that folder.
        motor_names (:obj:`list` of :obj:`str`): Names of the scanned motors, e.g ["samRx", "samRz"],
            these define the order of the motor dimensions. Defaults to None, in which case the
            scanned motors are found automatically.
        frames_per_position (:obj:`int`): The number of frames collected at each motor position.
            Defaults to None, in which case it is found from the motor positions.

    Attributes:
        abs_path_to_h5_file (:obj:`str`): Absolute path to the folder holding the scan files.
        config (:obj:`darling.io.metadata.APS20ID`): The beamline meta-data configuration.
        scan_params (:obj:`dict`): The scan parameters of the most recently loaded scan.
        sensors (:obj:`dict`): The per-frame monitor values of the most recently loaded scan.
    """

    number_of_motors = None

    def __init__(self, abs_path_to_data, motor_names=None, frames_per_position=None):
        self.config = darling.io.metadata.APS20ID(abs_path_to_data)
        self.config.frames_per_position = frames_per_position
        self.abs_path_to_h5_file = self.config.directory
        self.motor_names = motor_names
        self.scan_params = None
        self.sensors = None

    def scan_ids(self):
        """The scan ids of all (non-dark) scan files in the data folder.

        Returns:
            :obj:`list` of :obj:`str`: The scan ids in increasing order.
        """
        return self.config.scan_ids()

    def fetch(self, key, scan_id=None):
        """Fetch a value from the h5 file of a scan.

        Args:
            key (:obj:`str`): The key to fetch from the h5 file. (full h5 path in the h5 file
                or the short name of a motor, e.g samRy)
            scan_id (:obj:`str`): The scan id to fetch from. Defaults to None, in which case the
                most recently loaded scan is used.

        Returns:
            :obj:`numpy.ndarray`: The value from the h5 file. When the scan is spread over
                several files the values of all the files are concatenated.
        """
        if scan_id is None:
            if self.scan_params is None:
                raise ValueError("No scan has been loaded, please provide a scan_id.")
            scan_id = self.scan_params["scan_id"]
            if isinstance(scan_id, list):
                scan_id = scan_id[-1]
        values = []
        for filename in self.config.get_files(scan_id):
            with h5py.File(filename, "r") as h5file:
                values.append(h5file[self.config.motor_path(key)][...])
        return values[0] if len(values) == 1 else np.concatenate(values)

    def fetch_scan_motor(self, scan_id, scan_motor):
        """Fetch the value of a motor that is static within a scan but changes between scans.

        Args:
            scan_id (:obj:`str`): The scan id to fetch from.
            scan_motor (:obj:`str`): Short name of the motor, e.g samRz, or its h5 path.

        Returns:
            :obj:`float`: The mean readback of the motor during the scan.
        """
        return float(np.mean(self.fetch(scan_motor, scan_id)))

    def dark_frames(self, scan_id, roi=None):
        """Load the dark frames of a scan.

        The dark frames are collected in separate files directly before and after the scan, in
        the same folder. For scan number N these are ``<sample>_dark_before_<N-1>.h5`` and
        ``<sample>_dark_after_<N+1>.h5``.

        Args:
            scan_id (:obj:`str`): The scan id of the scan (not of the dark files).
            roi (:obj:`tuple` of :obj:`int`): row_min row_max and column_min and column_max,
                defaults to None, in which case the full detector is loaded.

        Returns:
            :obj:`numpy.ndarray`: All the dark frames that are found, of shape=(n,a,b).
        """
        dark_files = self.config.get_dark_files(scan_id)
        if len(dark_files) == 0:
            raise FileNotFoundError(
                f"No dark_before or dark_after files numbered next to scan {scan_id} "
                f"found in {self.config.directory}"
            )
        r1, r2, c1, c2 = roi if roi else (None, None, None, None)
        frames = []
        for dark_file in dark_files:
            with h5py.File(dark_file, "r") as h5f:
                # depending on the detector the dark frames are stored either as
                # data or as dark data, the other one is a single empty frame.
                candidates = [
                    h5f[name]
                    for name in (self.config.DARK_NAME, self.config.DATA_NAME)
                    if name in h5f
                ]
                dset = max(candidates, key=lambda d: d.shape[0])
                frames.append(dset[:, r1:r2, c1:c2])
        return np.concatenate(frames, axis=0)

    def dark(self, scan_id, roi=None, return_std=False):
        """Load the mean dark image of a scan, the average of all its dark frames.

        Args:
            scan_id (:obj:`str`): The scan id of the scan (not of the dark files).
            roi (:obj:`tuple` of :obj:`int`): row_min row_max and column_min and column_max,
                defaults to None, in which case the full detector is loaded.
            return_std (:obj:`bool`): Also return the per-pixel standard deviation of the dark
                frames. Defaults to False.

        Returns:
            :obj:`numpy.ndarray`: The mean dark image of shape=(a,b) and type np.float32. With
                return_std=True the standard deviation image of the same shape is also returned.
        """
        frames = self.dark_frames(scan_id, roi)
        mean = frames.mean(axis=0).astype(np.float32)
        if return_std:
            return mean, frames.std(axis=0).astype(np.float32)
        return mean

    def __call__(self, scan_id, roi=None):
        """Load a scan

        Args:
            scan_id (:obj:`str`): scan id to load from, e.g "522" for the scan file numbered
                000522. The file name of the scan may also be given. When the scan is spread
                over several files the scan id is a range of file numbers, e.g "522-540", or
                a comma separated list of file numbers, e.g "522,525,528".
            roi (:obj:`tuple` of :obj:`int`): row_min row_max and column_min and column_max,
                defaults to None, in which case all data is loaded

        Returns:
            data, motors : data of shape=(a,b,m) or (a,b,m,n) and the motor arrays as
                a grid of shape=(k,m) or (k,m,n) where k is the number of scanned motors.
                When no motor is scanned (e.g darks) the motor array is empty and the data
                has shape=(a,b,m) where m is the number of images.

        """
        self.scan_params, self.sensors = self.config(scan_id, self.motor_names)

        scan_shape = tuple(int(s) for s in self.scan_params["scan_shape"])
        grid = self.config.grid

        if self.number_of_motors is not None and len(grid) != self.number_of_motors:
            found = [os.path.basename(mn) for mn in self.scan_params["motor_names"]]
            raise ValueError(
                f"Expected {self.number_of_motors} scanned motor(s) but found {len(grid)}: {found} "
                f"in scan {scan_id}. Use the motor_names argument to select the scanned motors."
            )

        number_of_frames = int(np.sum(self.scan_params["frames_per_file"]))

        number_of_positions = int(np.prod(scan_shape))
        frames_per_position = int(self.scan_params["frames_per_position"])

        # ensure that the data is on a monotonically increasing grid (zigzag scans etc).
        # destination is the place of each frame in the sorted scan.
        if len(grid) == 0:
            # a motorless series of images, e.g darks
            destination = np.arange(number_of_frames)
        elif len(grid) == 1 and frames_per_position == 1:
            # the frames of a 1D scan are simply sorted by the motor position
            destination = np.empty(number_of_frames, dtype=int)
            destination[np.argsort(self.config.positions[0], kind="stable")] = (
                np.arange(number_of_frames)
            )
        else:
            # each frame is sent to the grid point that is closest to its motor positions.
            steps = [
                np.argmin(np.abs(p[:, None] - g[None, :]), axis=1)
                for p, g in zip(self.config.positions, grid)
            ]
            destination = np.ravel_multi_index(steps, scan_shape)
            counts = np.bincount(destination, minlength=number_of_positions)
            if not np.all(counts == frames_per_position):
                raise ValueError(
                    f"The frames of scan {scan_id} do not fill the {scan_shape} motor grid "
                    f"with {frames_per_position} frame(s) per position."
                )

        # the frames are read file by file straight into their place in the data array.
        r1, r2, c1, c2 = roi if roi else (None, None, None, None)
        data, first = None, 0
        for h5file, n in zip(
            self.scan_params["h5files"], self.scan_params["frames_per_file"]
        ):
            with h5py.File(h5file, "r") as h5f:
                block = h5f[self.scan_params["data_name"]][:, r1:r2, c1:c2]
            if data is None:
                shape = (*block.shape[1:], number_of_positions)
                if frames_per_position == 1:
                    data = np.empty(shape, block.dtype)
                else:
                    # frames at the same position are summed, in a type that holds the sum.
                    dtype = block.dtype
                    if dtype.kind in "ui" and dtype.itemsize < 4:
                        dtype = np.dtype(np.uint32 if dtype.kind == "u" else np.int32)
                    data = np.zeros(shape, dtype)
            if frames_per_position == 1:
                data[:, :, destination[first : first + n]] = np.moveaxis(block, 0, -1)
            else:
                for frame, place in zip(block, destination[first : first + n]):
                    data[:, :, place] += frame
            first += n
        data = data.reshape((*data.shape[:2], *scan_shape))

        if len(grid) == 0:
            motors = np.array([], dtype=np.float32)
        else:
            motors = np.array(np.meshgrid(*grid, indexing="ij")).astype(np.float32)

        return _ascontiguousarrays(data, motors)


class APSRockingScan(APSScan):
    """Load a 1D rocking scan collected at the APS 20-ID beamline.

    A rocking scan is a set of 2D detector images collected while one motor (typically samRx)
    is fly-scanned. Each scan is stored in its own h5 file, the scan id is the number of that file.

    .. code-block:: python

        reader = darling.io.reader.APSRockingScan("/path/to/data/gh2/test_gh2_10000")
        dset = darling.DataSet(reader, scan_id="522")

    Several rocking scans that were collected at different positions of a second motor can be
    stacked into a 2D (mosa) scan by passing a list of scan ids together with the second motor.

    .. code-block:: python

        dset = darling.DataSet(reader, scan_id=["522", "525", "528"], scan_motor="samRz")

    Args:
        abs_path_to_data (:obj:`str`): Absolute path to the folder holding the scan files, or to
            one of the scan files in that folder.
        motor_names (:obj:`list` of :obj:`str`): Name of the scanned motor, e.g ["samRx"].
            Defaults to None, in which case the scanned motor is found automatically.
    """

    number_of_motors = 1


class APSMosaScan(APSScan):
    """Load a 2D mosa scan that is stored in a single h5 file at the APS 20-ID beamline.

    A mosa scan is a set of 2D detector images collected over a grid of two motors (typically
    samRx and samRz). All frames are expected in a single h5 file with one motor readback per frame,
    the scan id is the number of that file. The motor grid is found from the motor positions,
    the frames can be collected in any order.

    .. code-block:: python

        reader = darling.io.reader.APSMosaScan("/path/to/data", motor_names=["samRx", "samRz"])
        dset = darling.DataSet(reader, scan_id="530")

    NOTE: When the mosa scan is instead stored as one rocking scan file per step of the second
    motor, use APSRockingScan with a list of scan ids.

    Args:
        abs_path_to_data (:obj:`str`): Absolute path to the folder holding the scan files, or to
            one of the scan files in that folder.
        motor_names (:obj:`list` of :obj:`str`): Names of the two scanned motors, these define
            the order of the two motor dimensions. Defaults to None, in which case the scanned
            motors are found automatically.
    """

    number_of_motors = 2


if __name__ == "__main__":
    pass
