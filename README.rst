DARLING
------------------------------------
the python **[D]ark** field x-ray microscopy **[A]nalysis** & **[R]econstruction** **[L]ibrary** for rapid data **[IN]spection** & **[G]raphing**

.. image:: https://img.shields.io/badge/platform-cross--platform-brightgreen.svg
   :target: https://www.python.org/
   :alt: cross-platform

.. image:: https://img.shields.io/badge/code-pure%20python-blue.svg
   :target: https://www.python.org/
   :alt: pure python

.. image:: https://github.com/AxelHenningsson/darling/actions/workflows/pytest-linux-py310.yml/badge.svg
   :target: https://github.com/AxelHenningsson/darling/actions/workflows/pytest-linux-py310.yml
   :alt: tests ubuntu-linux

.. image:: https://img.shields.io/badge/code%20style-black-000000.svg
   :target: https://github.com/psf/black
   :alt: code style black

.. image:: https://img.shields.io/badge/docs-sphinx-blue.svg
   :target: https://axelhenningsson.github.io/darling/
   :alt: Sphinx documentation

Citation
------------------------------------
If you use ``darling`` in your research, please cite the following papers.

.. code-block:: bibtex

   Henningsson A, Frankus F T, Cretton A A W, Shukla A, Gayoso Padula A, La Bella M, Haack J, Staeck S, Poulsen H F and Winther G (2026) Multi-peak diffraction analysis for enhanced orientation mapping in dark-field X-ray microscopy of deformed metals using Darling. Submitted to the proceedings of the 46th Risø International Symposium on Materials Science: Characterization of Evolving Microstructures in Metals, IOP Conf. Ser.: Mater. Sci. Eng. In review as of May 13, 2026.
   Shukla A, Henningsson A, Cretton A A W and Yildirim C (2026) Direct visualization, segmentation and quantification of dislocation cells in cold-rolled Fe-3% Si using dark-field X-ray microscopy. Submitted to the proceedings of the 46th Risø International Symposium on Materials Science: Characterization of Evolving Microstructures in Metals, IOP Conf. Ser.: Mater. Sci. Eng. In review as of May 13, 2026.

BibTeX is available here: `citation.bib <docs/_static/citation.bib>`_

Usecase
------------------------------------------------

================================================
Loading & plotting Data
================================================

Darling collects many useful tools in the ``properties`` and ``transforms`` modules.

For example, it is possible to segment per-pixel peaks and extract features from them. Color-coding the the mean motor position of the first peak per pixel gives a mosaicity map as shown below.


.. code-block:: python

   import matplotlib.pyplot as plt

   import darling

   # replace with your own data path
   path_to_data, _, _ = darling.io.assets.domains()
   dset = darling.DataSet(path_to_data, scan_id="1.1")

   # segment per-pixel peaks and extract features
   peakmap = darling.properties.peaks(dset.data, k=4, coordinates=dset.motors)

   # color code the scan based on the first peak-maxima mean motor position
   rgbmap, colorkey, colorgrid = darling.transforms.rgb(
      peakmap.mean, coordinates=dset.motors
   )

   plt.figure()
   plt.imshow(rgbmap)
   plt.show()


.. image:: https://github.com/AxelHenningsson/darling/blob/main/docs/source/images/domains_mosa.png?raw=true
   :align: center


for more examples see the externally hosted documentation at https://axelhenningsson.github.io/darling/

Single Gaussian on a 2D mosaicity scan
------------------------------------------------

Fit a correlated Gaussian peak with a constant background at every detector
pixel. To compare relative widths across the domains map, smooth every pixel
with the same motor-space kernel and report the fitted combined FWHM in degrees.

.. code-block:: python

   import numpy as np
   import matplotlib.pyplot as plt
   from darling import filters, io, properties

   _, data, motors = io.assets.domains("1.1")
   sigma = 0.5  # motor steps on each axis
   smoothed = filters.gaussian_filter(data.astype(np.float64), sigma=sigma, axis=(0, 1))
   fit = properties.curvefit.fit_2D_gaussian(smoothed, motors, tolerance=1e-5)
   fwhm = properties.curvefit.combined_fwhm(fit)
   plt.imshow(fwhm, vmin=0)
   plt.colorbar(label="Fitted combined FWHM (degrees)")
   plt.show()

Adam jointly fits the Gaussian and one constant background per detector
pixel. Peak amplitude is height above that background. Pass
``return_background=True`` to receive ``fit, background``. The background
coefficients are ``[0, 0, offset]`` in motor coordinates. The seven entries of ``fit`` are the
amplitude, two centers, two marginal sigmas, correlation and validity flag.

A preliminary plane provides the signal used to initialize the peak and set
the residual weights. By default, each residual is weighted by that signal
divided by its maximum, with a minimum weight of 0.2. ``weight_power`` raises
that weight to the specified power (default 1). ``tolerance`` is the absolute
target for the weighted mean squared residual in peak-height units (default
``1e-3``). The example uses ``1e-5`` because stopping early can bias the fitted
width, especially when the peak is close to the kernel width.

``combined_fwhm(fit)`` combines the two fitted marginal widths directly,
including any broadening from smoothing. Use the same smoothing settings
when comparing maps. Widths far beyond the sampled motor range are poorly
constrained. To estimate an intrinsic width on a nearly uniform grid, pass
``motors`` and ``smoothing_sigma=sigma`` explicitly. That optional calculation
subtracts the kernel covariance and returns NaN for peaks unresolved in either
principal direction. It assumes the peak is well inside the scan.

Installation
------------------------------------------------
The latest release is on PyPI

.. code-block:: bash

    pip install darling-pypi

From source the key is simply to clone and pip install

.. code-block:: bash

    git clone https://github.com/AxelHenningsson/darling.git
    cd darling
    pip install -e .

In general, you probably want to install in a fresh virtual environment as

.. code-block:: bash

   python3 -m venv .venv_darling
   source .venv_darling/bin/activate
   git clone https://github.com/AxelHenningsson/darling.git
   cd darling
   pip install -e .

use

.. code-block:: bash

   source .venv_darling/bin/activate

whenever you want to activate the environment. To add your env into a jupyter kernel such that
you can use it in an interactive notebook you may add the following two commands:

.. code-block:: bash

   pip install ipykernel
   python -m ipykernel install --user --name=darling

================================================
Note on jupyter & the ESRF slurm cluster
================================================

In the main ESRF slurm Python jupyter kernel it is possible to do the following hack to get the latest `darling` running.

.. code-block:: bash

   git clone https://github.com/AxelHenningsson/darling.git
   sys.path.insert(0, os.path.abspath('./darling'))
   import darling

This trick is possible since that all dependencies of `darling` are already installed in the big Python jupyter kernel at ESRF.


The following snippet has also been verified to work on the ESRF slurm cluster 19 Dec 2024 in a browser terminal:

.. code-block:: bash

   python3 -m venv .venv_darling
   source .venv_darling/bin/activate
   git clone https://github.com/AxelHenningsson/darling.git
   cd darling
   pip install -e .
   pip install ipykernel
   python -m ipykernel install --user --name=darling

This approach should work on other clusters as well, as long as some user permission to install exists.

Documentation
------------------------------------------------
Darling hosts documentation at https://axelhenningsson.github.io/darling/



Authors
------------------------------------
``darling`` is written and maintained by:

`Axel Henningsson <https://github.com/AxelHenningsson>`_,

with important early contributions from:
`Felix Tristan Frankus <https://github.com/fetrifra>`_ and
`Adam André William Cretton <https://github.com/adcret>`_

The core ideas of this library was originally written during a beamtime at ESRF id03D.

If you are interested in collaborating with us on DFXM data analysis, please reach out to us at: naxhe@dtu.dk
and we can discuss the possibilities.

