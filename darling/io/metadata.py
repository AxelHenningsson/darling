"""The metadata module is intended to contain easy configuration for the different beamlines/ changes
in beamline data storage formatting.

The ID03 object is used internally by darling to interface the ESRF ID03 beamline data storage.
It contains specific information on how to fetch motor names, scan shapes and other meta-data from
a h5 file.

The APS20ID object is the corresponding interface to data collected at the APS 20-ID beamline,
where each scan is written to its own h5 file (EPICS areaDetector, DXchange style layout) and no
scan command is stored.
"""

import fnmatch
import glob
import itertools
import os
import re

import h5py
import numpy as np


class ID03(object):
    """The configuration object parses & fetches meta-data on the used motors and
    scan configuration from the h5 file. This one is specific to the ID03 beamline
    at the ESRF following the bliss configuration.

    Args:
        abs_path_to_h5_file (str): The absolute path to the h5 file.
    """

    def __init__(self, abs_path_to_h5_file):
        self.abs_path_to_h5_file = abs_path_to_h5_file

        # These are the places to fetch the motor steps and names from the scan commands
        # for instance argfetch[]["motor_steps"]["ascan"] will return that the argument
        # at the 3rd place in ascan motor(0) start(1) stop(2) steps(3) ... is the number of steps
        # and argfetch[]["motor_names"]["ascan"] will return that the motor name is at the
        # 0th place in ascan motor(0) start(1) stop(2) steps(3)... etc. This is a bliss
        # configuration specific to the macro implementation at ID03.

        self.scan_arg_pos = {
            "motor_steps": {
                "ascan": [3],
                "fscan": [3],
                "a2scan": [6],  # [6, 6] I think these are actually 1D scans
                "d2scan": [6, 6],
                "fscan2d": [3, 7],
                "loopscan": [0],
                "amesh": [3, 7], # added by fefra
            },
            "motor_names": {
                "ascan": [0],
                "fscan": [0],
                "a2scan": [0],  # [0, 3] I think these are actually 1D scans
                "d2scan": [0, 3],
                "fscan2d": [0, 4],
                "amesh": [0, 4], #added by fefra
            },
        }

        # tells us which motors are integrated in the scan command
        self.is_integrated = {
            "ascan": [False],
            "fscan": [True],
            "a2scan": [False],  # [False, False] I think these are actually 1D scans
            "d2scan": [False, False],
            "fscan2d": [False, True],
            "loopscan": [None],
            "amesh": [False, False], # added by fefra
        }

        # These are the expected h5 mappings between the scan command motor names and the
        # corresponding motor values storage location in the h5 file.
        self.motor_map = {
            "ccmth": "instrument/positioners/ccmth",
            "s8vg": "instrument/positioners/s8vg",
            "s8vo": "instrument/positioners/s8vo",
            "s8ho": "instrument/positioners/s8ho",
            "s8hg": "instrument/positioners/s8hg",
            "chi": "instrument/chi/value",
            "phi": "instrument/phi/value",
            "mu": "instrument/positioners/mu",
            "diffrz": "instrument/diffrz/data",
            "diffry": "instrument/diffry/data",
            "diffrx": "instrument/diffrx/data",
            "omega": "instrument/positioners/omega",
            "ux": "instrument/positioners/ux",
            "uy": "instrument/positioners/uy",
            "uz": "instrument/positioners/uz",
            "mainx": "instrument/positioners/mainx",
            "obx": "instrument/positioners/obx",
            "oby": "instrument/positioners/oby",
            "obz": "instrument/positioners/obz",
            "obz3": "instrument/positioners/obz3",
            "obpitch": "instrument/positioners/obpitch",
            "obyaw": "instrument/positioners/obyaw",
            "sovg": "instrument/positioners/sovg",
            "sovo": "instrument/positioners/sovo",
            "soho": "instrument/positioners/soho",
            "sohg": "instrument/positioners/sohg",
            "cdx": "instrument/positioners/cdx",
            "dcx": "instrument/positioners/dcx",
            "dcz": "instrument/positioners/dcz",
            "ffz": "instrument/positioners/ffz",
            "ffy": "instrument/positioners/ffy",
            "ffsel": "instrument/positioners/ffsel",
            "x_pixel_size": "instrument/pco_ff/x_pixel_size",
            "y_pixel_size": "instrument/pco_ff/y_pixel_size",
        }

        self.fallback_motor_map = {
            self.motor_map["mu"]: "instrument/mu/data",
            self.motor_map["chi"]: "instrument/positioners/chi",
            self.motor_map["phi"]: "instrument/positioners/phi",
            self.motor_map["soho"]: "instrument/soho/value",
            self.motor_map["ux"]: "instrument/positioners/samx",
            self.motor_map["uy"]: "instrument/positioners/samy",
            self.motor_map["uz"]: "instrument/positioners/samz",
            self.motor_map["omega"]: "instrument/omega/data",
        }

        # these are names of additional sensors that run independently of motors.
        # this is reserved for things stored in 1.2, 2.2, 3.2 etc... as opposed
        # to 1.1, 2.1, 3.1 etc... which are the scan ids for the motors.
        self.sensor_names = {
            "pico4": "instrument/pico4/data",
            "pico3": "instrument/pico3/data",
            "current": "instrument/current/data",
            "elapsed_time": "instrument/elapsed_time/value",
        }

    def __call__(self, scan_id):
        """Return a dictionary of scan parameters, including scan shape, motor names etc.

        The possible scan_command options for ID03 are

        .. code-block:: bash

            ascan motor start stop intervals ...
            fscan motor start stop steps ...
            a2scan motor1 start1 stop1 motor2 start2 stop2 intervals ...
            d2scan motor1 start1 stop1 motor2 start2 stop2 intervals ...
            fscan2d motor1 start1 stop1 steps1 motor2 start2 stop2 steps2 ...

        The used command should be located under title in the h5 file. This
        command is parsed to extract the scan shape, motor names and other
        meta-data parameters.

        Args:
            scan_id (:obj:`str`):scan id to load from, e.g 1.1, 2.1 etc...

        Returns:
            :obj:`dict`: scan_params, dictionary of scan parameters;
                scan_params["scan_command"], scan_params["scan_shape"],
                scan_params["motor_names"], scan_params["integrated_motors"],
                scan_params["data_name"]
        """
        scan_params = {}
        scan_params["scan_command"] = self._get_scan_command(scan_id)
        scan_params["scan_shape"] = self._get_scan_shape(scan_params)
        scan_params["motor_names"] = self._get_motor_names(
            scan_params, scan_id, scan_params["scan_shape"]
        )
        scan_params["integrated_motors"] = self._get_integrated_motors(scan_params)
        scan_params["data_name"] = self._get_data_name(
            scan_id, scan_params["scan_shape"]
        )
        scan_params["scan_id"] = scan_id

        scan_params["invariant_motors"] = self._get_invariant_motors(
            scan_params["motor_names"], scan_id
        )

        sensors = self._get_sensor_data(scan_id)

        return scan_params, sensors

    def _get_scan_command(self, scan_id):
        """The string representation of the scan command.

        the possible scan_command options are
            ascan motor start stop intervals ...
            fscan motor start stop steps ...
            a2scan motor1 start1 stop1 motor2 start2 stop2 intervals ...
            d2scan motor1 start1 stop1 motor2 start2 stop2 intervals ...
            fscan2d motor1 start1 stop1 steps1 motor2 start2 stop2 steps2 ...

        Args:
            scan_id (:obj:`str`):scan id to load from, e.g 1.1, 2.1 etc...

        Returns:
            :obj:`str`: The used scan command, e.g fscan2d motor1 start1 stop1 ....
        """
        with h5py.File(self.abs_path_to_h5_file, "r") as h5f:
            scan_command = h5f[scan_id]["title"][()].decode("utf-8")
        return scan_command

    def _get_scan_shape(self, scan_params):
        """Fetch the shape of the scan from the scan command.

        Returns:
            :obj:`tuple` of :obj:`int`: The shape of the scan.
        """
        command = scan_params["scan_command"].split(" ")[0]
        params = np.array(scan_params["scan_command"].split(" ")[1:])
        scan_shape = params[self.scan_arg_pos["motor_steps"][command]].astype(int)
        if command in ["a2scan", "ascan", "amesh"]: #added by fefra
            for i in range(len(scan_shape)):
                scan_shape[i] += 1
        return scan_shape

    def _get_invariant_motors(self, moving_motor_names, scan_id):
        """Fetch the invariant motors from the hdf5 file.

        These are motors that do not change with the scan command.
        I.e they are static for the dataset.

        Args:
            moving_motor_names (:obj:`list` of :obj:`str`): The names of the scanned motors
                (not to add to the invariant motors).
            scan_id (:obj:`str`): The scan id to load from.

        Returns:
            :obj:`dict`: The invariant motors.
        """
        invariant_motors = {}
        with h5py.File(self.abs_path_to_h5_file, "r") as h5f:
            for motor_key, h5_motor_path in self.motor_map.items():
                if (moving_motor_names is None) or (
                    h5_motor_path not in moving_motor_names
                ):
                    # this is a static motor, lets see if we can find it in the hdf5 file
                    fallback = (
                        self.fallback_motor_map[h5_motor_path]
                        if h5_motor_path in self.fallback_motor_map
                        else None
                    )

                    if h5_motor_path in h5f[scan_id]:
                        invariant_motors[motor_key] = h5f[scan_id][h5_motor_path][()]
                    elif fallback is not None and fallback in h5f[scan_id]:
                        invariant_motors[motor_key] = h5f[scan_id][fallback][()]
                    else:
                        pass

        return invariant_motors

    def _get_motor_names(self, scan_params, scan_id, scan_shape):
        """Fetch motor names from the scan command.

        Returns:
            :obj:`list` of :obj:`str`: The names of the motors in the scan.
        """
        command = scan_params["scan_command"].split(" ")[0]
        params = scan_params["scan_command"].split(" ")[1:]

        if command == "loopscan":
            return None

        trial_motor_names = [
            self.motor_map[params[i]] for i in self.scan_arg_pos["motor_names"][command]
        ]

        motor_names = []

        # we expect the number of motor values to be the same as the
        # number of scan points: np.prod(scan_shape)
        expected_number_of_frames = np.prod(scan_shape)

        with h5py.File(self.abs_path_to_h5_file, "r") as h5f:
            for motor_name in trial_motor_names:
                fallback = (
                    self.fallback_motor_map[motor_name]
                    if motor_name in self.fallback_motor_map
                    else None
                )

                # for each motor name check if the motor name exists with
                # the expected number of values. If not, try the fallback naming
                # and finally fail if nothing else works.
                if (
                    motor_name in h5f[scan_id]
                    and h5f[scan_id][motor_name].size == expected_number_of_frames
                ):
                    motor_names.append(motor_name)
                elif (
                    fallback is not None
                    and fallback in h5f[scan_id]
                    and h5f[scan_id][fallback].size == expected_number_of_frames
                ):
                    motor_names.append(fallback)
                else:
                    raise ValueError(
                        f"Could not find {motor_name} with fallback name {fallback}"
                    )

        return motor_names

    def _get_integrated_motors(self, scan_params):
        """Mark the motor names that are integrated in the scan command.

        Returns:
            :obj:`list` of :obj:`bool`: A list of booleans marking which motors are integrated.
        """
        command = scan_params["scan_command"].split(" ")[0]
        return self.is_integrated[command]

    def _get_sensor_data(self, scan_id):
        """Fetch the sensor data from the h5 file.

        This is reserved for things stored in 1.2, 2.2, 3.2 etc... as opposed
        to 1.1, 2.1, 3.1 etc... which are the scan ids for the motors.

        this includes things like the pico4 current data that monitors the direct beam current.

        Returns:
            :obj:`dict`: The sensor data.
        """
        sensor_scan_id = scan_id.split(".")[0] + ".2"
        sensors = {}
        with h5py.File(self.abs_path_to_h5_file, "r") as h5f:
            for sensor_name, h5_sensor_path in self.sensor_names.items():
                if sensor_scan_id in h5f and h5_sensor_path in h5f[sensor_scan_id]:
                    sensors[sensor_name] = h5f[sensor_scan_id][h5_sensor_path][()]
                else:
                    sensors[sensor_name] = None
        return sensors

    def _get_data_name(self, scan_id, scan_shape):
        """Find the h5 key to the stack of DFXM images.

        This is done by iterating all keys and checking for a
        key that is (1) a dataset (2) 3-dimensional, i.e a stack
        of 2D images, and (3) has first dimension that matches the
        shape of the scan, i. if a 10x8 mosa scan was made the dataset
        should have shape[0]==80 etc.

        Args:
            scan_id (:obj:`str`): scan id to load from, e.g 1.1, 2.1 etc...
            scan_shape (:obj:``tuple): The number of scan steps in each motor dimension

        Returns:
            :obj:`str`: h5 key to the stack of DFXM images.
        """
        leafs = []

        def get_leaf(name, obj):
            leafs.append(name)

        with h5py.File(self.abs_path_to_h5_file, "r") as h5f:
            h5f[scan_id].visititems(get_leaf)
            while len(leafs) > 0:
                leaf = leafs.pop()
                if (
                    isinstance(h5f[scan_id][leaf], h5py.Dataset)
                    and len(h5f[scan_id][leaf].shape) == 3
                    and h5f[scan_id][leaf].shape[0] == np.prod(scan_shape)
                ):
                    return leaf
        raise ValueError("No dataset found in h5 file")


class APS20ID(object):
    """Meta-data configuration for the APS 20-ID beamline (EPICS areaDetector h5 files).

    At 20-ID every scan is written to its own h5 file in a common folder. The files are named
    ``<sample>_<number>[.<detector>].h5``, e.g ``test_gh2_10000_000522.h5`` or
    ``test_lambda750k_10000_000458.lmd.h5``. Dark frames are collected in separate files in the
    same folder, numbered in sequence with the scan: ``<sample>_dark_before_<number - 1>.h5``
    and ``<sample>_dark_after_<number + 1>.h5``. Inside each file the layout is

    .. code-block:: bash

        exchange/data          image stack, shape=(number_of_frames, rows, columns)
        exchange/theta         nominal position of the fly-scanned motor, one value per frame
        instrument/...         motor readbacks, one value per frame or a single snapshot value

    No scan command is stored in these files. The scan is instead described by ``exchange/theta``
    together with the motor readbacks that vary from frame to frame.

    The scanned motors are found by looking through all the motor positions that are stored in
    the file(s) of the scan (see motor_groups) and keeping the ones that move. Motors that move
    together, e.g the axes of a hexapod that follows the scattering angle, are treated as one
    scan dimension and are listed in scan_params["coupled_motors"].

    A scan can be spread over several files, e.g when a fly scan is repeated at each step of a
    second (and third) motor. The scan id is then a range of file numbers, "522-540", or a comma
    separated list of file numbers, "522,525,528". The frames of all the files are then treated
    as one scan.

    Several frames can be collected at each motor position, either by repeating the scan (give
    the files of all the repeats as the scan id) or by taking several frames per position
    within a file. Frames at the same motor positions are found from the motor positions,
    scan_params["frames_per_position"] holds how many there are per position.

    The files of a scan can also carry different names and live in different folders, e.g a
    strain scan with one file per step of 2theta, named ``<dataset>_tth00``, ``<dataset>_tth01``
    and so on. The scan id is then a pattern for the file names, "<dataset>_tth*", or "all"
    for all the scan files, and the data path a pattern for the folders when there are several.

    Args:
        abs_path_to_data (:obj:`str`): Absolute path to the folder holding the scan files, or to
            one of the scan files in that folder. A pattern that matches several folders, e.g
            "/data/sample_tth*", or a list of folders may also be given.

    Attributes:
        directory (:obj:`str`): Absolute path to the (first) folder holding the scan files.
        directories (:obj:`list` of :obj:`str`): All the folders holding the scan files.
        motor_map (:obj:`dict`): Mapping from short motor names to their h5 paths.
        sensor_names (:obj:`dict`): Mapping from short sensor names to their h5 paths.
        motor_groups (:obj:`list` of :obj:`str`): The h5 groups that are searched for scanned
            motors. Motors outside of the motor map are named by their h5 path.
        ignored_motors (:obj:`list` of :obj:`str`): Datasets with a path that contains any of
            these are never taken as scanned motors.
        motor_tolerance (:obj:`float`): A motor that moves less than this over a scan is static.
        motor_tolerances (:obj:`dict`): Tolerances of single motors, by their short name, that
            are used instead of motor_tolerance.
        readbacks (:obj:`dict`): The per-frame positions of all the motors that were looked at
            in the most recently parsed scan.
        frames_per_position (:obj:`int`): The number of frames that are collected at each motor
            position. Defaults to None, in which case it is found from the motor positions.
        positions (:obj:`list` of :obj:`numpy.ndarray`): The per-frame positions of the scanned
            motors of the most recently parsed scan.
        grid (:obj:`list` of :obj:`numpy.ndarray`): The unique positions visited by each of the
            scanned motors of the most recently parsed scan.
    """

    DATA_NAME = "exchange/data"
    DARK_NAME = "exchange/data_dark"
    THETA_NAME = "exchange/theta"

    _file_pattern = re.compile(r"^(?P<stem>.+?)_(?P<number>\d+)(?P<ext>(\.\w+)?\.h5)$")

    def __init__(self, abs_path_to_data):
        paths = (
            [abs_path_to_data]
            if isinstance(abs_path_to_data, str)
            else abs_path_to_data
        )
        self.directories = []
        for path in paths:
            matches = sorted(glob.glob(path)) if glob.has_magic(path) else [path]
            for match in matches:
                folder = match if os.path.isdir(match) else os.path.dirname(match)
                if folder not in self.directories:
                    self.directories.append(folder)
        if len(self.directories) == 0:
            raise FileNotFoundError(f"No data folder found at {abs_path_to_data}")
        self.directory = self.directories[0]

        # These are the expected h5 mappings between short motor names and the
        # corresponding motor values storage location in the h5 file.
        self.motor_map = {
            # E-hutch sample stage
            "samX": "instrument/SMS/E/HR/samX",
            "samY": "instrument/SMS/E/HR/samY",
            "samZ": "instrument/SMS/E/HR/samZ",
            "samRx": "instrument/SMS/E/HR/samRx",
            "samRy": "instrument/SMS/E/HR/samRy",
            "samRz": "instrument/SMS/E/HR/samRz",
            # E-hutch sample hexapod (Zonda 1)
            "RotTX": "instrument/SMS/E/HR/RotTX",
            "RotTY": "instrument/SMS/E/HR/RotTY",
            "RotTZ": "instrument/SMS/E/HR/RotTZ",
            "RotRX": "instrument/SMS/E/HR/RotRX",
            "RotRY": "instrument/SMS/E/HR/RotRY",
            "RotRZ": "instrument/SMS/E/HR/RotRZ",
            # 3DXRD detector stage
            "DetX": "instrument/DMS/DetX",
            "DetY": "instrument/DMS/DetY",
            "DetZ": "instrument/DMS/DetZ",
            # objective lens hexapod (Zonda 2), obrx is the scattering angle (2theta) of the
            # objective. It is listed first, when several axes move together the first one
            # in this map represents the scan dimension.
            "obrx": "instrument/DMS/Zonda/rx",
            "obry": "instrument/DMS/Zonda/ry",
            "obrz": "instrument/DMS/Zonda/rz",
            "obx": "instrument/DMS/Zonda/x",
            "oby": "instrument/DMS/Zonda/y",
            "obz": "instrument/DMS/Zonda/z",
            # beam and detector settings
            "energy": "instrument/HRM/Energy",
            "exposure_time": "instrument/Detector/DetAcqTime",
        }

        # these are per-frame monitors that run independently of the motors.
        self.sensor_names = {
            "current": "instrument/StorageRing/SRCurrent",
            "timestamp": "NDArray/NDArrayTimeStamp",
        }

        # the h5 groups that are searched for scanned motors, on top of the motor map.
        self.motor_groups = [
            "instrument/SMS",
            "instrument/DMS",
            "instrument/BCS/E/TXM_LENS",
            "instrument/HRM",
        ]

        # datasets in the motor groups that are not motors, or that have unreliable readbacks.
        self.ignored_motors = ["tilt1", "tilt2", "pivot", "PZT"]

        # a readback that moves less than this over a scan is considered static.
        self.motor_tolerance = 1e-3

        # motors with their own tolerance. The scattering angle of the objective is scanned
        # over a very small range in a strain scan (delta 2theta = -2 * strain * tan(theta)
        # is below a millidegree at 42 keV), the readback of the hexapod is stable to a few
        # microdegrees.
        self.motor_tolerances = {"obrx": 2e-5, "obry": 2e-5, "obrz": 2e-5}

        # motors with positions that are correlated above this move together.
        self.coupling_tolerance = 0.99

        # the number of frames that are collected at each motor position, None finds it.
        self.frames_per_position = None

        self.positions = None
        self.grid = None
        self.readbacks = None

    def motor_path(self, motor):
        """Translate a short motor name (e.g samRx) to its h5 path. Full h5 paths are returned as is.

        Args:
            motor (:obj:`str`): Short motor name or full h5 path.

        Returns:
            :obj:`str`: The h5 path of the motor.
        """
        return self.motor_map.get(motor, motor)

    def _files(self):
        """All numbered h5 files in the data folder(s) as (number, is_dark, path) tuples."""
        files = []
        for directory in self.directories:
            for filename in os.listdir(directory):
                if filename.startswith("."):
                    # hidden files, e.g the ._<name> files that macOS writes on external drives
                    continue
                match = self._file_pattern.match(filename)
                if match is not None:
                    stem = match.group("stem")
                    is_dark = "_dark_" in stem or stem.endswith("_dark")
                    files.append(
                        (
                            int(match.group("number")),
                            is_dark,
                            os.path.join(directory, filename),
                        )
                    )
        return sorted(files)

    def scan_ids(self):
        """The scan ids (file numbers) of all non-dark scan files in the data folder.

        Returns:
            :obj:`list` of :obj:`str`: The scan ids in increasing order.
        """
        return [str(number) for number, is_dark, _ in self._files() if not is_dark]

    def _find_file(self, name):
        """The absolute path of a file given by its path or by its name in a data folder."""
        if os.path.isfile(name):
            return name
        for directory in self.directories:
            if os.path.isfile(os.path.join(directory, name)):
                return os.path.join(directory, name)
        return None

    def get_file(self, scan_id):
        """Find the absolute path of the h5 file that holds a scan.

        Args:
            scan_id (:obj:`str`): The scan number, e.g "522" or "000522", or the name of (or
                absolute path to) the scan file.

        Returns:
            :obj:`str`: Absolute path to the h5 file.
        """
        scan_id = str(scan_id)
        if self._find_file(scan_id) is not None:
            return self._find_file(scan_id)
        if not scan_id.isdigit():
            raise ValueError(
                f"scan_id must be a scan number or a file name, but got {scan_id}"
            )
        matches = [
            path for number, is_dark, path in self._files() if number == int(scan_id)
        ]
        if len(matches) == 0:
            raise FileNotFoundError(
                f"No h5 file with scan number {scan_id} found in {self.directories}"
            )
        if len(matches) > 1:
            raise ValueError(
                f"Several h5 files with scan number {scan_id} found: {matches}"
            )
        return matches[0]

    def get_files(self, scan_id):
        """Find the absolute paths of all the h5 files that make up a scan.

        Args:
            scan_id (:obj:`str`): One of

                - a single scan number or file name, see get_file().
                - a range of scan numbers, e.g "522-540". This selects all the non-dark scan
                  files with a number in the (inclusive) range.
                - a comma separated list of scan numbers, e.g "522,525,528".
                - a pattern for the names of the scan files, e.g "sample_tth*" for the files
                  sample_tth00_000522.h5, sample_tth01_000525.h5 and so on. The pattern is
                  matched against the file name without its number and ending.
                - "all" for all the non-dark scan files in the data folder(s).

        Returns:
            :obj:`list` of :obj:`str`: Absolute paths to the h5 files, ordered by scan number.
        """
        scan_id = str(scan_id).strip()
        if self._find_file(scan_id) is not None:
            return [self._find_file(scan_id)]
        if scan_id.isdigit():
            return [self.get_file(scan_id)]
        if re.fullmatch(r"\d+\s*-\s*\d+", scan_id):
            first, last = [int(number) for number in scan_id.split("-")]
            files = [
                path
                for number, is_dark, path in self._files()
                if first <= number <= last and not is_dark
            ]
            if len(files) == 0:
                raise FileNotFoundError(
                    f"No scan files with numbers in the range {scan_id} found in "
                    f"{self.directories}"
                )
            return files
        if re.fullmatch(r"[\d\s,]+", scan_id):
            return [self.get_file(number.strip()) for number in scan_id.split(",")]

        pattern = "*" if scan_id == "all" else scan_id
        files = [
            path
            for number, is_dark, path in self._files()
            if not is_dark
            and fnmatch.fnmatch(
                self._file_pattern.match(os.path.basename(path)).group("stem"), pattern
            )
        ]
        if len(files) == 0:
            raise FileNotFoundError(
                f"No scan files with a name matching {scan_id} found in {self.directories}"
            )
        return files

    def get_dark_files(self, scan_id):
        """Find the dark files that were collected directly before and after a scan.

        The dark files are in the same folder as the scan files and are numbered in sequence
        with them. The dark collected before scan number N is numbered N-1 and carries
        ``dark_before`` in its file name, the dark collected after is numbered N+1 and carries
        ``dark_after``, e.g

        .. code-block:: bash

            data_dark_before_001167.h5
            data_001168.h5
            data_dark_after_001169.h5

        When the scan is made up of several files the dark files of all of these are returned.

        Args:
            scan_id (:obj:`str`): The scan id of the scan, see get_files().

        Returns:
            :obj:`list` of :obj:`str`: Absolute paths to the dark files that were found.
        """
        numbers = [
            int(self._file_pattern.match(os.path.basename(f)).group("number"))
            for f in self.get_files(scan_id)
            if self._file_pattern.match(os.path.basename(f))
        ]
        dark_files = []
        for n, is_dark, path in self._files():
            filename = os.path.basename(path)
            before = "dark_before" in filename and (n + 1) in numbers
            after = "dark_after" in filename and (n - 1) in numbers
            if is_dark and (before or after):
                dark_files.append(path)
        return dark_files

    def __call__(self, scan_id, motor_names=None):
        """Return a dictionary of scan parameters, including scan shape, motor names etc.

        Args:
            scan_id (:obj:`str`): The scan number or file name of the scan, or a range or
                list of scan numbers when the scan is spread over several files, see get_files().
            motor_names (:obj:`list` of :obj:`str`): Short names or h5 paths of the scanned
                motors. Defaults to None, in which case the scanned motors are taken to be
                the mapped motors with a position that varies over the scan.

        Returns:
            :obj:`dict`: scan_params, dictionary of scan parameters;
                scan_params["scan_command"], scan_params["scan_shape"],
                scan_params["motor_names"], scan_params["integrated_motors"],
                scan_params["data_name"], scan_params["scan_id"],
                scan_params["invariant_motors"], scan_params["coupled_motors"],
                scan_params["fly_motor"],
                scan_params["h5file"], scan_params["h5files"],
                scan_params["frames_per_file"], scan_params["frames_per_position"],
                scan_params["stepped_by"]
            :obj:`dict`: sensors, dictionary of per-frame monitor values.
        """
        h5files = self.get_files(scan_id)
        motor_names = self._as_short_names(motor_names)

        scan_params = {}
        frames_per_file, theta, readbacks, sensors = [], [], [], []
        for h5file in h5files:
            with h5py.File(h5file, "r") as h5f:
                n = h5f[self.DATA_NAME].shape[0]
                frames_per_file.append(n)
                candidates = self._get_candidates(h5f, motor_names)
                readbacks.append(self._get_readbacks(h5f, n, candidates))
                theta.append(self._get_theta(h5f, n, readbacks[-1]))
                sensors.append(self._get_sensor_data(h5f))
        number_of_frames = int(np.sum(frames_per_file))

        theta = None if any(t is None for t in theta) else np.concatenate(theta)
        readbacks = {
            name: np.concatenate([r[name] for r in readbacks])
            for name in readbacks[0]
            if all(name in r for r in readbacks)
        }
        sensors = {
            name: (
                None
                if any(sensor[name] is None for sensor in sensors)
                else np.concatenate([np.ravel(sensor[name]) for sensor in sensors])
            )
            for name in sensors[0]
        }

        moving = self._get_moving_motors(readbacks, motor_names)
        if len(moving) == 0 and theta is not None and np.ptp(theta) > 0:
            # no readback follows the scan (e.g when dark frames are counted in the
            # readbacks), the nominal positions are then the only description of the scan.
            readbacks[self.THETA_NAME] = theta
            moving = [self.THETA_NAME]
        fly_motor = self._get_fly_motor(readbacks, moving, theta)
        if motor_names is None:
            moving, coupled = self._get_independent_motors(
                readbacks, moving, fly_motor, theta
            )
            moving, coupled = self._drop_followers(
                readbacks, moving, coupled, fly_motor, theta
            )
            moving, coupled, stepped_by = self._prefer_mapped_motors(
                readbacks, moving, coupled, fly_motor, theta
            )
        else:
            coupled, stepped_by = {}, {}
        scan_params["stepped_by"] = {
            self.motor_path(name): dict(info, motor=self.motor_path(info["motor"]))
            for name, info in stepped_by.items()
        }
        scan_params["coupled_motors"] = {
            self.motor_path(name): [self.motor_path(other) for other in others]
            for name, others in coupled.items()
        }
        scanned = moving + [other for others in coupled.values() for other in others]
        scan_params["invariant_motors"] = {
            name: float(np.mean(values))
            for name, values in readbacks.items()
            if name in self.motor_map and name not in scanned
        }

        positions = [
            theta if (name == fly_motor and theta is not None) else readbacks[name]
            for name in moving
        ]

        scan_params["motor_names"] = [self.motor_path(name) for name in moving]
        scan_params["integrated_motors"] = [name == fly_motor for name in moving]
        scan_params["fly_motor"] = fly_motor
        scan_params["data_name"] = self.DATA_NAME
        scan_params["scan_id"] = scan_id
        scan_params["h5file"] = h5files[0]
        scan_params["h5files"] = h5files
        scan_params["frames_per_file"] = frames_per_file

        try:
            grid = self._get_grid(
                positions, scan_params["integrated_motors"], self.frames_per_position
            )
        except ValueError as error:
            ranges = {name: float(np.ptp(readbacks[name])) for name in moving}
            raise ValueError(
                f"{error} The motors found to move in scan {scan_id}, with the range of "
                f"their motion, are {ranges}"
            ) from None
        if len(grid) == 0:
            # a motorless series of images, e.g darks
            scan_params["scan_shape"] = np.array([number_of_frames], dtype=int)
        else:
            scan_params["scan_shape"] = np.array([len(g) for g in grid], dtype=int)
        scan_params["frames_per_position"] = number_of_frames // int(
            np.prod(scan_params["scan_shape"])
        )
        scan_params["scan_command"] = self._get_scan_command(moving, grid)

        self.positions = positions
        self.grid = grid
        self.readbacks = readbacks

        return scan_params, sensors

    def _get_theta(self, h5f, number_of_frames, readbacks=None):
        """The nominal positions of the fly-scanned motor, one per frame, or None if not stored.

        When fewer positions than frames are stored, either the scan is repeated (e.g at each
        step of a second motor) or several frames are taken at each position before the motor
        moves on. The motor readbacks tell which of the two it is.
        """
        if self.THETA_NAME not in h5f:
            return None
        theta = h5f[self.THETA_NAME][()].astype(np.float64).ravel()
        if theta.size == 0 or number_of_frames % theta.size != 0:
            return None
        repeats = number_of_frames // theta.size
        tiled, repeated = np.tile(theta, repeats), np.repeat(theta, repeats)
        if repeats == 1 or np.ptp(theta) == 0 or not readbacks:
            return tiled

        def agreement(candidate):
            # how well the readback of any of the motors follows these positions
            """Largest correlation of the candidate with any motor readback of the scan."""
            best = 0.0
            for values in readbacks.values():
                values = np.asarray(values, dtype=np.float64).ravel()
                if values.size != number_of_frames or not np.ptp(values) > 0:
                    continue
                correlation = abs(np.corrcoef(candidate, values)[0, 1])
                if np.isfinite(correlation):
                    best = max(best, correlation)
            return best

        return repeated if agreement(repeated) > agreement(tiled) else tiled

    def _as_short_names(self, motor_names):
        """Translate motor names that are given as mapped h5 paths to their short names."""
        if motor_names is None:
            return None
        inverse = {path: name for name, path in self.motor_map.items()}
        return [inverse.get(name, name) for name in motor_names]

    def _get_candidates(self, h5f, motor_names):
        """All the datasets of a file that could be a scanned motor, as {name: h5 path}.

        These are the mapped motors, the datasets of the motor groups and the motors that
        were asked for by name. Motors outside of the motor map are named by their h5 path.
        """
        candidates = dict(self.motor_map)
        mapped = set(self.motor_map.values())

        def visit(name, obj):
            """Collect the datasets of a motor group that are neither mapped nor ignored."""
            path = f"{group}/{name}"
            if (
                isinstance(obj, h5py.Dataset)
                and path not in mapped
                and not any(ignored in path for ignored in self.ignored_motors)
            ):
                candidates[path] = path

        for group in self.motor_groups:
            if group in h5f:
                h5f[group].visititems(visit)

        if motor_names is not None:
            candidates.update(
                {name: name for name in motor_names if name not in candidates}
            )
        return candidates

    def _get_independent_motors(self, readbacks, moving, fly_motor, theta):
        """Split the moving motors into independent scan dimensions and coupled followers.

        Motors that move together make up a single scan dimension. The first motor of such
        a group (the fly motor first, then in the order of the motor map) represents the
        dimension, the others are returned as coupled to it.

        Returns:
            :obj:`list` of :obj:`str`: The motors that each make up a scan dimension.
            :obj:`dict`: The motors that follow each of these.
        """

        def position(name):
            """Positions of a motor over the scan."""
            return (
                theta if (name == fly_motor and theta is not None) else readbacks[name]
            )

        def correlated(a, b):
            """True when two motors moved together over the scan."""
            if np.ptp(a) == 0 or np.ptp(b) == 0:
                return False
            return abs(np.corrcoef(a, b)[0, 1]) > self.coupling_tolerance

        ordered = sorted(moving, key=lambda name: name != fly_motor)
        independent, coupled = [], {}
        for name in ordered:
            for leader in independent:
                if correlated(position(leader), readbacks[name]):
                    coupled.setdefault(leader, []).append(name)
                    break
            else:
                independent.append(name)
        return independent, coupled

    def _fills_grid(self, positions, grid):
        """True if the frames fill the motor grid with the same number of frames per point."""
        if len(grid) == 0:
            return True
        number_of_frames = len(positions[0])
        number_of_positions = int(np.prod([len(g) for g in grid]))
        if len(grid) == 1 and number_of_positions == number_of_frames:
            return True
        steps = [
            np.argmin(np.abs(p[:, None] - g[None, :]), axis=1)
            for p, g in zip(positions, grid)
        ]
        flat = np.ravel_multi_index(steps, [len(g) for g in grid])
        counts = np.bincount(flat, minlength=number_of_positions)
        return bool(np.all(counts == counts[0]) and counts[0] > 0)

    def _drop_followers(self, readbacks, moving, coupled, fly_motor, theta):
        """Remove moving motors that are not a dimension of the scan.

        A motor that follows another one step for step, e.g a detector that is moved along
        with the scattering angle of the objective, moves but does not add a dimension to the
        scan: with it the frames do not fill the motor grid. When this is the case the
        smallest set of motors is removed that makes the frames fill the grid. Motors outside
        of the motor map are removed first. The removed motors are listed as coupled to the
        remaining motor that they follow the closest.

        Returns:
            :obj:`list` of :obj:`str`: The motors that each make up a scan dimension.
            :obj:`dict`: The motors that follow each of these.
        """

        def position(name):
            """Positions of a motor over the scan."""
            return (
                theta if (name == fly_motor and theta is not None) else readbacks[name]
            )

        def fills(names):
            """True when the named motors span a full scan grid."""
            positions = [position(name) for name in names]
            integrated = [name == fly_motor for name in names]
            try:
                grid = self._get_grid(positions, integrated, self.frames_per_position)
            except ValueError:
                return False
            return self._fills_grid(positions, grid)

        if len(moving) < 2 or fills(moving):
            return moving, coupled

        # a motor that moves together with a scanned motor may show the steps of the scan
        # where the scanned motor itself does not, e.g when its readback is unsteady.
        options = [
            [name] if name == fly_motor else [name] + coupled.get(name, [])
            for name in moving
        ]
        for choice in itertools.product(*options):
            if list(choice) != list(moving) and fills(list(choice)):
                swapped = {}
                for name, chosen in zip(moving, choice):
                    others = [o for o in [name] + coupled.get(name, []) if o != chosen]
                    if len(others) > 0:
                        swapped[chosen] = others
                return list(choice), swapped

        # the fly motor is always a scan dimension, unmapped motors are the first to go.
        droppable = [name for name in moving if name != fly_motor]
        droppable = sorted(droppable, key=lambda name: name in self.motor_map)
        for number in range(1, len(droppable) + (fly_motor is not None)):
            for dropped in itertools.combinations(droppable, number):
                kept = [name for name in moving if name not in dropped]
                if not fills(kept):
                    continue
                coupled = {name: list(others) for name, others in coupled.items()}
                for name in dropped:
                    correlation = [
                        abs(np.corrcoef(position(leader), readbacks[name])[0, 1])
                        for leader in kept
                    ]
                    leader = kept[int(np.nanargmax(correlation))]
                    coupled.setdefault(leader, []).append(name)
                    coupled[leader] += coupled.pop(name, [])
                return kept, coupled
        return moving, coupled

    def _prefer_mapped_motors(self, readbacks, moving, coupled, fly_motor, theta):
        """Name a scan dimension by a motor of the motor map when it is led by another motor.

        The readback of a scanned motor can be too unsteady to tell its steps apart, while
        a motor that is moved along with it shows them clearly, e.g the objective 2theta
        (obrx) and the detector that follows it. The scan dimension is then found from the
        second motor. Here such a dimension is handed back to the mapped motor: its position
        at each step is the mean of its readback over the frames of the step. If these means
        do not increase or decrease steadily over the steps a straight line through them is
        used instead. The positions in readbacks are replaced by these step positions.

        Returns:
            :obj:`list` of :obj:`str`: The motors that each make up a scan dimension.
            :obj:`dict`: The motors that follow each of these.
            :obj:`dict`: For each renamed dimension, the motor that its steps were found
                from ("motor"), how its positions were set ("positions", "mean" or "fit")
                and the largest deviation of the step means from the fitted line
                ("deviation").
        """
        stepped_by = {}
        unmapped = [
            name
            for name in moving
            if name not in self.motor_map
            and name != fly_motor
            and any(other in self.motor_map for other in coupled.get(name, []))
        ]
        if len(unmapped) == 0:
            return moving, coupled, stepped_by

        positions = [
            theta if (name == fly_motor and theta is not None) else readbacks[name]
            for name in moving
        ]
        try:
            grid = self._get_grid(
                positions,
                [name == fly_motor for name in moving],
                self.frames_per_position,
            )
        except ValueError:
            return moving, coupled, stepped_by

        moving = list(moving)
        coupled = {name: list(others) for name, others in coupled.items()}
        for leader in unmapped:
            i = moving.index(leader)
            follower = [name for name in self.motor_map if name in coupled[leader]][0]
            step = np.argmin(np.abs(positions[i][:, None] - grid[i][None, :]), axis=1)
            means = np.array(
                [readbacks[follower][step == k].mean() for k in range(len(grid[i]))]
            )
            if len(means) < 2:
                continue
            line = np.polyval(np.polyfit(grid[i], means, 1), grid[i])
            steady = np.all(np.diff(means) > 0) or np.all(np.diff(means) < 0)
            if not steady and line[0] == line[-1]:
                continue
            readbacks[follower] = (means if steady else line)[step]
            moving[i] = follower
            coupled[follower] = [leader] + [
                name for name in coupled.pop(leader) if name != follower
            ]
            stepped_by[follower] = dict(
                motor=leader,
                positions="mean" if steady else "fit",
                deviation=float(np.abs(means - line).max()),
            )
        return moving, coupled, stepped_by

    def _get_readbacks(self, h5f, number_of_frames, candidates):
        """Per-frame positions of the candidate motors.

        Motors that are stored as a single snapshot value for the file are repeated for
        every frame, such a motor can only change from file to file.
        """
        readbacks = {}
        for name, path in candidates.items():
            if path not in h5f or h5f[path].dtype.kind not in "fiu":
                continue
            values = h5f[path][()].astype(np.float64).ravel()
            if values.size == number_of_frames:
                readbacks[name] = values
            elif values.size == 1:
                readbacks[name] = np.full(number_of_frames, values[0])
        return readbacks

    def _get_moving_motors(self, readbacks, motor_names):
        """Short names of the scanned motors."""
        if motor_names is not None:
            for name in motor_names:
                if name not in readbacks:
                    raise ValueError(
                        f"Could not find positions in the scan file(s) for the motor {name}"
                    )
            return list(motor_names)
        return [
            name
            for name, values in readbacks.items()
            if np.ptp(values) > self.motor_tolerances.get(name, self.motor_tolerance)
        ]

    def _get_fly_motor(self, readbacks, moving, theta):
        """The short name of the motor that exchange/theta describes.

        This is the moving motor with the readback that follows theta the closest.
        """
        if theta is None or len(moving) == 0 or np.ptp(theta) == 0:
            return None
        if len(moving) == 1:
            return moving[0]
        correlation = [
            abs(np.corrcoef(theta, readbacks[name])[0, 1]) for name in moving
        ]
        return moving[int(np.argmax(correlation))]

    def _get_grid(self, positions, integrated_motors, frames_per_position=None):
        """The unique positions visited by each scanned motor.

        The nominal positions of the fly-scanned motor are exact, so these are simply the
        unique values. The remaining (stepped) motors are given by noisy readbacks, these are
        grouped into the steps of the scan.

        Several frames can be collected at each position. With frames_per_position=None this
        is found from the positions: repeated nominal positions of the fly-scanned motor, and
        readbacks of a stepped motor that fall in equally sized, well separated groups.

        Returns:
            :obj:`list` of :obj:`numpy.ndarray`: The sorted unique positions of each motor.
        """
        if len(positions) == 0:
            return []

        number_of_frames = len(positions[0])
        grid = [None] * len(positions)
        known = 1
        for i, (values, integrated) in enumerate(zip(positions, integrated_motors)):
            if integrated:
                grid[i] = np.unique(np.round(values, 6))
                known *= len(grid[i])
        missing = [i for i in range(len(positions)) if grid[i] is None]
        for i in missing:
            if len(missing) > 1 or number_of_frames % known != 0:
                grid[i] = self._get_steps(positions[i])
            elif frames_per_position is not None:
                grid[i] = self._cluster(
                    positions[i], number_of_frames // (known * frames_per_position)
                )
            else:
                grid[i] = self._get_steps(positions[i], number_of_frames // known)

        number_of_positions = int(np.prod([len(g) for g in grid]))
        expected = frames_per_position
        if expected is None:
            expected = max(number_of_frames // number_of_positions, 1)
        if number_of_positions * expected != number_of_frames:
            raise ValueError(
                f"The scanned motors visit {[len(g) for g in grid]} positions"
                f"{'' if frames_per_position is None else f' with {expected} frames each'}"
                f" which does not match the {number_of_frames} frames of the scan. Use the "
                f"motor_names argument to select the scanned motors."
            )
        return grid

    def _get_steps(self, values, max_number_of_steps=None):
        """The steps of a stepped motor that may have several frames at each step.

        In a step scan every position of a motor is visited by the same number of frames
        (the frames per position times the positions of the other motors). The readbacks are
        therefore split at the gaps that are large compared to the largest gap, when this
        gives equally sized groups these are the steps of the motor. Otherwise the readbacks
        are grouped by _cluster(), into max_number_of_steps steps when this is given.
        """
        order = np.sort(values)
        gaps = np.diff(order)
        if len(gaps) > 0 and gaps.max() > 0:
            split = np.flatnonzero(gaps > 0.3 * gaps.max()) + 1
            sizes = np.diff(np.concatenate([[0], split, [len(order)]]))
            equal = len(sizes) > 1 and np.all(sizes == sizes[0])
            if max_number_of_steps is not None:
                repeats = len(order) // max_number_of_steps
                equal = (
                    equal
                    and len(sizes) < max_number_of_steps
                    and sizes[0] % repeats == 0
                )
            if equal:
                return np.array([np.mean(group) for group in np.split(order, split)])
        return self._cluster(values, max_number_of_steps)

    def _cluster(self, values, number_of_steps=None):
        """Group noisy readbacks of a stepped motor into the steps of the scan.

        Args:
            values (:obj:`numpy.ndarray`): The per-frame readbacks.
            number_of_steps (:obj:`int`): The number of steps of the motor. Defaults to None,
                in which case the readbacks are split at the gaps that are large compared to
                the range of the scan.

        Returns:
            :obj:`numpy.ndarray`: The mean readback of each step in increasing order.
        """
        order = np.sort(values)
        gaps = np.diff(order)
        if number_of_steps is None:
            split = np.flatnonzero(gaps > max(np.ptp(order) * 1e-2, 1e-9)) + 1
        else:
            split = np.sort(np.argsort(gaps)[::-1][: number_of_steps - 1]) + 1
        return np.array([np.mean(group) for group in np.split(order, split)])

    def _get_scan_command(self, moving, grid):
        """A string summary of the scan. This is inferred, no command is stored in the file."""
        if len(moving) == 0:
            return "static (inferred)"
        parts = [
            f"{os.path.basename(name)} {g[0]:.6g} {g[-1]:.6g} {len(g)}"
            for name, g in zip(moving, grid)
        ]
        return "flyscan " + " ".join(parts) + " (inferred)"

    def _get_sensor_data(self, h5f):
        """Fetch the per-frame monitors from the h5 file.

        Returns:
            :obj:`dict`: The sensor data.
        """
        sensors = {}
        for sensor_name, h5_sensor_path in self.sensor_names.items():
            if h5_sensor_path in h5f:
                sensors[sensor_name] = h5f[h5_sensor_path][()]
            else:
                sensors[sensor_name] = None
        return sensors
