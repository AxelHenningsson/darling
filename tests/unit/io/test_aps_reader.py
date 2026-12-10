import os
import shutil
import tempfile
import unittest

import h5py
import numpy as np

import darling


def _write_scan(path, data, motors, theta=None, dark_in_data_dark=True, darks=None):
    """Write a h5 file with the layout used at the APS 20-ID beamline.

    Args:
        path (str): Absolute path of the file to write.
        data (numpy.ndarray): Image stack of shape (frames, rows, columns).
        motors (dict): Per-frame readbacks of the E-hutch sample stage motors.
        theta (numpy.ndarray): Nominal positions of the fly motor. Not written if None.
        dark_in_data_dark (bool): Store dark frames as dark data (gh2) or as data (lambda).
        darks (numpy.ndarray): Dark frames. When given, the file is a dark file.
    """
    n = data.shape[0]
    empty = np.zeros((1, *data.shape[1:]), dtype=data.dtype)
    with h5py.File(path, "w") as f:
        if darks is None:
            f["exchange/data"] = data
            f["exchange/data_dark"] = empty
        elif dark_in_data_dark:
            f["exchange/data"] = empty
            f["exchange/data_dark"] = darks
        else:
            f["exchange/data"] = darks
            f["exchange/data_dark"] = empty
        f["exchange/data_white"] = empty
        if theta is not None:
            f["exchange/theta"] = theta
        for name in ["samX", "samY", "samZ", "samRx", "samRy", "samRz"]:
            f[f"instrument/SMS/E/HR/{name}"] = motors.get(name, np.zeros(n))
        f["instrument/HRM/Energy"] = np.array([42.0])
        f["instrument/StorageRing/SRCurrent"] = np.full(n, 150.0)
        f["NDArray/NDArrayTimeStamp"] = np.arange(n, dtype=float)


class TestAPSReaders(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.mkdtemp()
        self.rng = np.random.default_rng(0)
        self.rows, self.cols = 6, 9

        # a rocking scan (scan number 12) with dark files before and after. The readback
        # of the fly motor is slow and uneven, as is the case at the beamline.
        self.theta = np.linspace(-0.3, 0.25, 12)
        self.rocking = self._images(12)
        readback = self.theta + 0.03 + 0.01 * np.tile([1, -1], 6)
        _write_scan(
            self._path("sample_000012.h5"),
            self.rocking,
            {"samRx": readback, "samRy": np.full(12, 20.625)},
            theta=self.theta,
        )
        self.dark_before = np.full((5, self.rows, self.cols), 2, dtype=np.uint16)
        self.dark_after = np.full((5, self.rows, self.cols), 4, dtype=np.uint16)
        _write_scan(
            self._path("sample_dark_before_000011.h5"),
            self.dark_before,
            {},
            darks=self.dark_before,
            dark_in_data_dark=True,
        )
        _write_scan(
            self._path("sample_dark_after_000013.h5"),
            self.dark_after,
            {},
            darks=self.dark_after,
            dark_in_data_dark=False,
        )

    def tearDown(self):
        shutil.rmtree(self.directory)

    def _path(self, filename):
        return os.path.join(self.directory, filename)

    def _images(self, n):
        return self.rng.integers(0, 1000, size=(n, self.rows, self.cols)).astype(
            np.uint16
        )

    def test_scan_ids(self):
        reader = darling.io.reader.APSRockingScan(self.directory)
        self.assertEqual(reader.scan_ids(), ["12"])

    def test_init_from_file(self):
        reader = darling.io.reader.APSRockingScan(self._path("sample_000012.h5"))
        self.assertEqual(reader.abs_path_to_h5_file, self.directory)
        data, motors = reader("sample_000012.h5")
        self.assertEqual(data.shape, (self.rows, self.cols, 12))

    def test_rocking_scan(self):
        reader = darling.io.reader.APSRockingScan(self.directory)
        for scan_id in ["12", "000012"]:
            data, motors = reader(scan_id)
            self.assertEqual(data.shape, (self.rows, self.cols, 12))
            self.assertEqual(data.dtype, np.uint16)
            self.assertEqual(motors.shape, (1, 12))
            self.assertEqual(motors.dtype, np.float32)
            self.assertTrue(data.flags["C_CONTIGUOUS"])
            # the nominal positions are used, not the uneven readback
            np.testing.assert_allclose(motors[0], self.theta, atol=1e-6)
            np.testing.assert_array_equal(data, np.moveaxis(self.rocking, 0, -1))

        params = reader.scan_params
        self.assertEqual(params["motor_names"], ["instrument/SMS/E/HR/samRx"])
        self.assertEqual(params["integrated_motors"], [True])
        self.assertEqual(list(params["scan_shape"]), [12])
        self.assertAlmostEqual(params["invariant_motors"]["samRy"], 20.625)
        self.assertAlmostEqual(params["invariant_motors"]["energy"], 42.0)
        self.assertEqual(reader.sensors["current"].shape, (12,))

    def test_roi(self):
        reader = darling.io.reader.APSRockingScan(self.directory)
        data, motors = reader("12", roi=(1, 4, 2, 7))
        self.assertEqual(data.shape, (3, 5, 12))
        np.testing.assert_array_equal(
            data, np.moveaxis(self.rocking[:, 1:4, 2:7], 0, -1)
        )

    def test_dark(self):
        reader = darling.io.reader.APSRockingScan(self.directory)
        dark = reader.dark("12")
        self.assertEqual(dark.shape, (self.rows, self.cols))
        self.assertEqual(dark.dtype, np.float32)
        np.testing.assert_allclose(dark, 3.0)
        self.assertEqual(reader.dark("12", roi=(1, 4, 2, 7)).shape, (3, 5))

    def test_dark_sequence(self):
        # darks are numbered directly before and after the scan, other darks are not used
        other = np.full((5, self.rows, self.cols), 100, dtype=np.uint16)
        _write_scan(self._path("sample_dark_before_000020.h5"), other, {}, darks=other)
        reader = darling.io.reader.APSRockingScan(self.directory)
        names = [os.path.basename(f) for f in reader.config.get_dark_files("12")]
        self.assertEqual(
            sorted(names),
            ["sample_dark_after_000013.h5", "sample_dark_before_000011.h5"],
        )
        mean, std = reader.dark("12", return_std=True)
        np.testing.assert_allclose(mean, 3.0)
        np.testing.assert_allclose(std, 1.0)
        self.assertEqual(reader.scan_ids(), ["12"])

    def test_fetch(self):
        reader = darling.io.reader.APSRockingScan(self.directory)
        with self.assertRaises(ValueError):
            reader.fetch("samRy")
        reader("12")
        np.testing.assert_allclose(reader.fetch("samRy"), 20.625)
        np.testing.assert_allclose(reader.fetch("instrument/HRM/Energy"), 42.0)

    def test_dataset(self):
        reader = darling.io.reader.APSRockingScan(self.directory)
        dset = darling.DataSet(reader, scan_id="12")
        self.assertEqual(dset.data.shape, (self.rows, self.cols, 12))
        self.assertEqual(dset.motors.shape, (1, 12))
        dset.subtract(reader.dark("12"))
        self.assertEqual(dset.data.dtype, np.uint16)

    def test_mosa_scan_single_file(self):
        # a 2D scan in a single file where the fly scan in samRx is repeated at each
        # step of samRz. Every second row is collected in reverse (zigzag).
        m, n = 5, 4
        rx = np.linspace(-0.2, 0.2, m)
        rz = np.linspace(1.0, 1.3, n)
        RX, RZ = np.meshgrid(rx, rz, indexing="ij")
        images = self._images(m * n).reshape(m, n, self.rows, self.cols)

        frames, theta, readback_rz = [], [], []
        for j in range(n):
            order = range(m) if j % 2 == 0 else range(m - 1, -1, -1)
            for i in order:
                frames.append(images[i, j])
                theta.append(rx[i])
                readback_rz.append(rz[j] + 1e-5 * self.rng.standard_normal())
        theta = np.array(theta)
        _write_scan(
            self._path("sample_000030.h5"),
            np.array(frames),
            {"samRx": theta + 0.02, "samRz": np.array(readback_rz)},
            theta=theta,
        )

        reader = darling.io.reader.APSMosaScan(
            self.directory, motor_names=["samRx", "samRz"]
        )
        data, motors = reader("30")
        self.assertEqual(data.shape, (self.rows, self.cols, m, n))
        self.assertEqual(motors.shape, (2, m, n))
        np.testing.assert_allclose(motors[0], RX, atol=1e-6)
        np.testing.assert_allclose(motors[1], RZ, atol=1e-4)
        np.testing.assert_array_equal(data, np.moveaxis(images, (0, 1), (2, 3)))
        self.assertEqual(reader.scan_params["integrated_motors"], [True, False])

        # the motors are found automatically, and the motor order can be swapped
        reader = darling.io.reader.APSMosaScan(self.directory)
        data, motors = reader("30")
        self.assertEqual(data.shape, (self.rows, self.cols, m, n))

        reader = darling.io.reader.APSMosaScan(
            self.directory, motor_names=["samRz", "samRx"]
        )
        data, motors = reader("30")
        self.assertEqual(data.shape, (self.rows, self.cols, n, m))
        np.testing.assert_allclose(motors[1], RX.T, atol=1e-6)
        np.testing.assert_array_equal(data, np.moveaxis(images, (0, 1), (3, 2)))

        # a rocking reader refuses a 2D scan
        reader = darling.io.reader.APSRockingScan(self.directory)
        with self.assertRaises(ValueError):
            reader("30")

    def test_mosa_scan_from_rocking_scans(self):
        # a 2D scan stored as one rocking scan file per step of samRz.
        m, n = 12, 3
        rz = np.array([0.2, 0.0, 0.1])
        images = self._images(m * n).reshape(n, m, self.rows, self.cols)
        scan_ids = []
        for j in range(n):
            scan_id = str(40 + 3 * j)
            scan_ids.append(scan_id)
            _write_scan(
                self._path(f"sample_{int(scan_id):06d}.h5"),
                images[j],
                {"samRx": self.theta + 0.03, "samRz": np.full(m, rz[j])},
                theta=self.theta,
            )

        reader = darling.io.reader.APSRockingScan(self.directory)
        dset = darling.DataSet(reader, scan_id=scan_ids, scan_motor="samRz")
        self.assertEqual(dset.data.shape, (self.rows, self.cols, m, n))
        self.assertEqual(dset.motors.shape, (2, m, n))
        np.testing.assert_allclose(dset.motors[0, :, 0], self.theta, atol=1e-6)
        np.testing.assert_allclose(dset.motors[1, 0, :], np.sort(rz), atol=1e-6)
        # the scans are sorted by the samRz value
        for k, j in enumerate(np.argsort(rz)):
            np.testing.assert_array_equal(
                dset.data[..., k], np.moveaxis(images[j], 0, -1)
            )
        self.assertEqual(list(dset.scan_params["scan_shape"]), [m, n])

    def test_scan_spread_over_files(self):
        # a 3D scan stored as one rocking scan file per step of samRz and of a third motor
        # that is only stored as a single snapshot value in each file.
        m, n, o = 12, 3, 2
        rz = np.array([0.0, 0.1, 0.2])
        tth = np.array([10.0, 10.02])
        third = "instrument/DMS/Zonda/rx"
        images = self._images(m * n * o).reshape(m, n, o, self.rows, self.cols)
        number = 60
        for k in range(o):
            for j in range(n):
                path = self._path(f"sample_{number:06d}.h5")
                _write_scan(
                    path,
                    images[:, j, k],
                    {"samRx": self.theta + 0.03, "samRz": np.full(m, rz[j])},
                    theta=self.theta,
                )
                with h5py.File(path, "a") as f:
                    f[third] = np.array([tth[k]])
                _write_scan(
                    self._path(f"sample_dark_before_{number - 1:06d}.h5"),
                    self.dark_before,
                    {},
                    darks=self.dark_before,
                )
                number += 2

        # the 3D scan, the third motor is found automatically as obrx
        reader = darling.io.reader.APSScan(self.directory)
        data, motors = reader("60-70")
        self.assertEqual(data.shape, (self.rows, self.cols, m, n, o))
        self.assertEqual(motors.shape, (3, m, n, o))
        self.assertTrue(data.flags["C_CONTIGUOUS"])
        np.testing.assert_allclose(motors[0, :, 0, 0], self.theta, atol=1e-6)
        np.testing.assert_allclose(motors[1, 0, :, 0], rz, atol=1e-6)
        np.testing.assert_allclose(motors[2, 0, 0, :], tth, atol=1e-5)
        np.testing.assert_array_equal(data, np.moveaxis(images, (0, 1, 2), (2, 3, 4)))
        self.assertEqual(
            reader.scan_params["motor_names"],
            ["instrument/SMS/E/HR/samRx", "instrument/SMS/E/HR/samRz", third],
        )
        self.assertEqual(len(reader.config.get_dark_files("60-70")), 6)
        np.testing.assert_allclose(reader.dark("60-70"), 2.0)
        mean, std = reader.dark("60-70", return_std=True)
        np.testing.assert_allclose(std, 0.0)
        self.assertEqual(reader.fetch("samRz").shape, (m * n * o,))

        # a 2D slice of it, as a list of files and through the DataSet
        reader = darling.io.reader.APSMosaScan(self.directory)
        dset = darling.DataSet(reader, scan_id="60,62,64")
        self.assertEqual(dset.data.shape, (self.rows, self.cols, m, n))
        np.testing.assert_array_equal(
            dset.data, np.moveaxis(images[:, :, 0], (0, 1), (2, 3))
        )

        # the motors can be given as full h5 paths and in any order
        reader = darling.io.reader.APSScan(
            self.directory, motor_names=[third, "samRx", "samRz"]
        )
        data, motors = reader("60-70")
        self.assertEqual(data.shape, (self.rows, self.cols, o, m, n))
        np.testing.assert_array_equal(data, np.moveaxis(images, (0, 1, 2), (3, 4, 2)))

    def test_repeated_rocking_scans(self):
        # the rocking scan is repeated three times, the frames at each position are summed
        m, repeats = 12, 3
        images = self._images(m * repeats).reshape(repeats, m, self.rows, self.cols)
        images[0, 0] = np.iinfo(np.uint16).max
        images[1, 0] = np.iinfo(np.uint16).max
        for k in range(repeats):
            _write_scan(
                self._path(f"sample_{60 + k:06d}.h5"),
                images[k],
                {"samRx": self.theta + 0.03},
                theta=self.theta,
            )
        expected = np.moveaxis(images.astype(np.uint32).sum(axis=0), 0, -1)

        reader = darling.io.reader.APSRockingScan(self.directory)
        data, motors = reader("60-62")
        self.assertEqual(reader.scan_params["frames_per_position"], repeats)
        self.assertEqual(data.shape, (self.rows, self.cols, m))
        self.assertEqual(data.dtype, np.uint32)
        np.testing.assert_allclose(motors[0], self.theta, atol=1e-6)
        np.testing.assert_array_equal(data, expected)

        # a single scan is not affected
        data, _ = reader("60")
        self.assertEqual(reader.scan_params["frames_per_position"], 1)
        self.assertEqual(data.dtype, np.uint16)

        # the wrong number of frames per position is not accepted
        reader = darling.io.reader.APSRockingScan(self.directory, frames_per_position=5)
        with self.assertRaises(ValueError):
            reader("60-62")

    def test_several_frames_per_position_with_one_theta_per_position(self):
        # four frames are taken at each position of the scan before the motor moves on,
        # and the nominal positions are stored once per position, not once per frame.
        m, repeats = 12, 4
        images = self._images(m * repeats)
        _write_scan(
            self._path("sample_000075.h5"),
            images,
            {"samRz": np.repeat(self.theta, repeats) + 0.001},
            theta=self.theta,
        )
        expected = images.reshape(m, repeats, self.rows, self.cols).sum(
            axis=1, dtype=np.uint32
        )

        reader = darling.io.reader.APSRockingScan(self.directory)
        data, motors = reader("75")
        self.assertEqual(reader.scan_params["frames_per_position"], repeats)
        np.testing.assert_allclose(motors[0], self.theta, atol=1e-6)
        np.testing.assert_array_equal(data, np.moveaxis(expected, 0, -1))

    def test_several_frames_per_position_in_a_file(self):
        # four frames are taken at each position of the rocking scan, in a single file
        m, repeats = 12, 4
        images = self._images(m * repeats)
        theta = np.repeat(self.theta, repeats)
        _write_scan(
            self._path("sample_000070.h5"),
            images,
            {"samRx": theta + 0.03},
            theta=theta,
        )
        expected = images.reshape(m, repeats, self.rows, self.cols).sum(
            axis=1, dtype=np.uint32
        )

        reader = darling.io.reader.APSRockingScan(self.directory)
        data, motors = reader("70")
        self.assertEqual(reader.scan_params["frames_per_position"], repeats)
        self.assertEqual(data.shape, (self.rows, self.cols, m))
        np.testing.assert_allclose(motors[0], self.theta, atol=1e-6)
        np.testing.assert_array_equal(data, np.moveaxis(expected, 0, -1))

    def test_repeated_mosa_scan(self):
        # a rocking scan file per step of samRz, where each step is collected twice. The
        # readback of samRz differs slightly between the repeats.
        m, n, repeats = 12, 3, 2
        rz = np.array([0.0, 0.1, 0.2])
        images = self._images(m * n * repeats).reshape(
            n, repeats, m, self.rows, self.cols
        )
        number = 80
        for j in range(n):
            for k in range(repeats):
                _write_scan(
                    self._path(f"sample_{number:06d}.h5"),
                    images[j, k],
                    {"samRx": self.theta + 0.03, "samRz": np.array([rz[j] + 1e-4 * k])},
                    theta=self.theta,
                )
                number += 1
        expected = np.moveaxis(images.astype(np.uint32).sum(axis=1), (0, 1), (3, 2))

        for frames_per_position in (None, repeats):
            reader = darling.io.reader.APSMosaScan(
                self.directory, frames_per_position=frames_per_position
            )
            data, motors = reader("80-85")
            self.assertEqual(reader.scan_params["frames_per_position"], repeats)
            self.assertEqual(data.shape, (self.rows, self.cols, m, n))
            np.testing.assert_allclose(motors[0, :, 0], self.theta, atol=1e-6)
            np.testing.assert_allclose(motors[1, 0, :], rz, atol=1e-3)
            np.testing.assert_array_equal(data, expected)

    def test_step_grid_scan(self):
        # a step scan (as the bluesky mpe_step_grid_scan) with several frames at each motor
        # position, all in one file. There is no fly motor and the readbacks are noisy.
        for number, shape in ((90, (150,)), (91, (7, 120)), (92, (4, 3, 5))):
            repeats = 3
            names = ["samRx", "samRz", "samRy"][: len(shape)]
            axes = [np.linspace(-0.5, 0.5, n) + 2 * k for k, n in enumerate(shape)]
            points = int(np.prod(shape))
            images = self._images(points * repeats).reshape(
                *shape, repeats, self.rows, self.cols
            )
            index = np.repeat(np.arange(points), repeats)
            noise = lambda: 1e-5 * self.rng.standard_normal(points * repeats)
            readbacks = {
                name: axis[np.unravel_index(index, shape)[k]] + noise()
                for k, (name, axis) in enumerate(zip(names, axes))
            }
            _write_scan(
                self._path(f"sample_{number:06d}.h5"),
                images.reshape(-1, self.rows, self.cols),
                readbacks,
            )
            expected = np.moveaxis(
                images.sum(axis=len(shape), dtype=np.uint32), (-2, -1), (0, 1)
            )

            reader = darling.io.reader.APSScan(self.directory, motor_names=names)
            data, motors = reader(str(number))
            self.assertEqual(reader.scan_params["frames_per_position"], repeats)
            self.assertEqual(data.shape, (self.rows, self.cols, *shape))
            self.assertEqual(
                reader.scan_params["integrated_motors"], [False] * len(shape)
            )
            for k, axis in enumerate(axes):
                np.testing.assert_allclose(
                    np.unique(np.round(motors[k], 3)), np.round(axis, 3), atol=2e-3
                )
            np.testing.assert_array_equal(data, expected)

            # the motors are also found automatically, in the order of the motor map
            reader = darling.io.reader.APSScan(self.directory)
            data, _ = reader(str(number))
            self.assertEqual(sorted(data.shape[2:]), sorted(shape))
            self.assertEqual(reader.scan_params["frames_per_position"], repeats)

    def test_strain_scan_by_file_names(self):
        # a strain scan with one rocking scan file per step of 2theta (obrx), named
        # <dataset>_tth00, <dataset>_tth01, ... with a dark file before and after each.
        m, n = 12, 4
        # the steps of 2theta are far below a millidegree
        tth = -0.105 + 5e-5 * np.arange(n)
        images = self._images(m * n).reshape(n, m, self.rows, self.cols)
        darks = np.full((5, self.rows, self.cols), 7, dtype=np.uint16)
        detector_y = np.array([10.0, 10.4, 10.5, 11.3])

        def write(folder, k, number):
            name = f"strain_tth{k:02d}"
            _write_scan(
                os.path.join(folder, f"{name}_dark_before_{number - 1:06d}.h5"),
                darks,
                {},
                darks=darks,
            )
            path = os.path.join(folder, f"{name}_{number:06d}.h5")
            _write_scan(path, images[k], {"samRx": self.theta + 0.03}, theta=self.theta)
            with h5py.File(path, "a") as f:
                f["instrument/DMS/Zonda/rx"] = tth[k] + 2e-6 * self.rng.standard_normal(
                    m
                )
                # the detector is moved along with the objective at each step of 2theta,
                # but not in proportion to it.
                f["instrument/DMS/D4_1/y"] = np.array([detector_y[k]])
            _write_scan(
                os.path.join(folder, f"{name}_dark_after_{number + 1:06d}.h5"),
                darks,
                {},
                darks=darks,
            )

        def check(reader, scan_id):
            data, motors = reader(scan_id)
            names = reader.scan_params["motor_names"]
            # the detector follows the objective, it is not a dimension of the scan
            self.assertEqual(
                reader.scan_params["coupled_motors"],
                {"instrument/DMS/Zonda/rx": ["instrument/DMS/D4_1/y"]},
            )
            self.assertEqual(
                names, ["instrument/SMS/E/HR/samRx", "instrument/DMS/Zonda/rx"]
            )
            self.assertEqual(data.shape, (self.rows, self.cols, m, n))
            np.testing.assert_allclose(motors[1, 0, :], tth, atol=5e-6)
            np.testing.assert_array_equal(data, np.moveaxis(images, (0, 1), (3, 2)))
            self.assertEqual(len(reader.config.get_dark_files(scan_id)), 2 * n)
            np.testing.assert_allclose(reader.dark(scan_id), 7.0)

        # all the files in the same folder as other scans
        for k in range(n):
            write(self.directory, k, 200 + 3 * k)
        reader = darling.io.reader.APSScan(self.directory)
        check(reader, "strain_tth*")
        check(reader, "200-209")
        with self.assertRaises(FileNotFoundError):
            reader("other_tth*")

        # one folder per step of 2theta
        root = tempfile.mkdtemp()
        try:
            for k in range(n):
                folder = os.path.join(root, f"strain_tth{k:02d}")
                os.makedirs(folder)
                write(folder, k, 300 + 3 * k)
            reader = darling.io.reader.APSScan(os.path.join(root, "strain_tth*"))
            self.assertEqual(len(reader.config.directories), n)
            check(reader, "all")
            check(reader, "303,300,306,309")
        finally:
            shutil.rmtree(root)

    def test_strain_scan_with_unsteady_two_theta(self):
        # the readback of the objective 2theta (obrx) drifts while the frames are taken, so
        # that its steps can not be told apart. The detector that is moved along with it
        # shows the steps, the scan dimension is still named obrx.
        m, n = 12, 5
        tth = -0.105 + 1e-3 * np.arange(n)
        detector_y = 10.0 + 0.5 * np.arange(n)
        images = self._images(m * n).reshape(n, m, self.rows, self.cols)
        drift = np.linspace(-0.9e-3, 0.9e-3, m)
        for k in range(n):
            path = self._path(f"unsteady_tth{k:02d}_{400 + k:06d}.h5")
            _write_scan(path, images[k], {"samRx": self.theta + 0.03}, theta=self.theta)
            with h5py.File(path, "a") as f:
                f["instrument/DMS/Zonda/rx"] = tth[k] + drift
                f["instrument/DMS/D4_1/y"] = np.array([detector_y[k]])

        reader = darling.io.reader.APSScan(self.directory)
        data, motors = reader("unsteady_tth*")
        self.assertEqual(
            reader.scan_params["motor_names"],
            ["instrument/SMS/E/HR/samRx", "instrument/DMS/Zonda/rx"],
        )
        self.assertEqual(
            reader.scan_params["coupled_motors"],
            {"instrument/DMS/Zonda/rx": ["instrument/DMS/D4_1/y"]},
        )
        info = reader.scan_params["stepped_by"]["instrument/DMS/Zonda/rx"]
        self.assertEqual(info["motor"], "instrument/DMS/D4_1/y")
        self.assertEqual(info["positions"], "mean")
        self.assertEqual(data.shape, (self.rows, self.cols, m, n))
        np.testing.assert_allclose(motors[1, 0, :], tth, atol=1e-6)
        np.testing.assert_array_equal(data, np.moveaxis(images, (0, 1), (3, 2)))

    def test_coupled_motors(self):
        # a strain scan where the objective hexapod follows the scattering angle with
        # two of its axes at once. These make up a single scan dimension.
        m, n = 12, 4
        tth = np.linspace(10.0, 10.03, n)
        images = self._images(m * n).reshape(m, n, self.rows, self.cols)
        for j in range(n):
            path = self._path(f"sample_{80 + j:06d}.h5")
            _write_scan(
                path, images[:, j], {"samRx": self.theta + 0.03}, theta=self.theta
            )
            with h5py.File(path, "a") as f:
                f["instrument/DMS/Zonda/rx"] = np.full(m, tth[j])
                f["instrument/DMS/Zonda/y"] = np.full(
                    m, 100 * np.tan(np.radians(tth[j]))
                )
                f["instrument/DMS/SomeNewMotor"] = np.full(m, -2 * tth[j])
                f["instrument/SMS/E/HL/tilt1"] = self.rng.choice([-7.0, 0.0], size=m)

        reader = darling.io.reader.APSScan(self.directory)
        data, motors = reader("80-83")
        self.assertEqual(data.shape, (self.rows, self.cols, m, n))
        np.testing.assert_allclose(motors[1, 0, :], tth, atol=1e-5)
        np.testing.assert_array_equal(data, np.moveaxis(images, (0, 1), (2, 3)))
        params = reader.scan_params
        self.assertEqual(
            params["motor_names"],
            ["instrument/SMS/E/HR/samRx", "instrument/DMS/Zonda/rx"],
        )
        self.assertEqual(
            params["coupled_motors"],
            {
                "instrument/DMS/Zonda/rx": [
                    "instrument/DMS/Zonda/y",
                    "instrument/DMS/SomeNewMotor",
                ]
            },
        )

    def test_theta_only(self):
        # the readbacks do not have one value per frame, the scan is described by theta alone
        path = self._path("sample_000090.h5")
        _write_scan(path, self.rocking, {}, theta=self.theta[::-1].copy())
        with h5py.File(path, "a") as f:
            del f["instrument/SMS/E/HR/samRx"]
            f["instrument/SMS/E/HR/samRx"] = np.linspace(-1, 1, 17)
        reader = darling.io.reader.APSRockingScan(self.directory)
        data, motors = reader("90")
        np.testing.assert_allclose(motors[0], self.theta, atol=1e-6)
        np.testing.assert_array_equal(data, np.moveaxis(self.rocking[::-1], 0, -1))
        self.assertEqual(reader.scan_params["motor_names"], ["exchange/theta"])

    def test_motorless(self):
        reader = darling.io.reader.APSScan(self.directory)
        data, motors = reader("sample_dark_after_000013.h5")
        self.assertEqual(data.shape, (self.rows, self.cols, 5))
        self.assertEqual(motors.size, 0)


if __name__ == "__main__":
    unittest.main()
