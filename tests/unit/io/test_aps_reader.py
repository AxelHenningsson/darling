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

    def test_motorless(self):
        reader = darling.io.reader.APSScan(self.directory)
        data, motors = reader("sample_dark_after_000013.h5")
        self.assertEqual(data.shape, (self.rows, self.cols, 5))
        self.assertEqual(motors.size, 0)


if __name__ == "__main__":
    unittest.main()
