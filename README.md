DMCpyZEBRA
==========

DMCpyZEBRA is [DMCpy](https://github.com/Jakob-Lass/DMCPy) extended to the single-crystal diffractometer
[ZEBRA](https://www.psi.ch/en/sinq/zebra) at SINQ, Paul Scherrer Institute. It reads the HDF files of ZEBRA's area
detector and gives the tools of DMCpy for them: the catalogue of a beamtime folder, the sample and the UB (also the UB
stored in a file), cuts, the 3D viewer, a planner, and integrated intensities with export for FullProf. The functions for
DMC work as in DMCpy.

## Status: the geometry is not verified

The detector of ZEBRA is taken as a flat panel that tilts rigidly with the arm, so that it keeps facing the sample. That is
assumed, not measured. The pictures, tables and exported files that come from pixel positions say so ("UNVERIFIED
geometry"; the exported files on their first line). Further:

- The distance of the panel is the distance stored in the file less 20 mm by default, file by file (provisional; the status
  line gives both numbers). A change of the distance, zeros of gamma and nu and the centre pixel can be set by hand ("Detector
  calibration..." in
  the Files tab); the status line says when they are.
- The counts are not corrected for the efficiency of the pixels: no flat field has been measured. There is a place for one
  (`flatPanel.FLAT_FIELD`).
- Functions that hold only for DMC's cylindrical detector are refused on ZEBRA files with a message, as is the
  integration of bisecting scans (normal-beam scans only).

## Installation

In a fresh environment (venv or conda), from a copy of this repository:

```
pip install .            # the package
pip install .[gui]       # with the graphical front end (PyQt5)
pip install .[speed]     # with numba for faster cuts
```

## Graphical front end

```
zebragui [data_folder]
```

or `python -m DMCpyZEBRA.gui [data_folder]`. The settings are kept in the user's configuration folder, or in the file
named by the environment variable `DMCGUI_CONFIG`.

## Integrated intensities on ZEBRA

The Integrate tab predicts every reflection from the UB, looks for its peak round the prediction (1.5 degrees in A3 and 15
pixels either way by default, in Settings) and centres the region there, so that a UB that is a little off does not move the
region off the spot. The table shows the shift; with no peak above I/sigma 5, or with two in the window, the prediction is kept
and the table says so. On ZEBRA the vertical radius of the regions is 0.24 1/Å by default: the spots are tall. On ZEBRA the tab
shows three methods, shape, 3D Gaussian and intArea:

- **shape** (the default on ZEBRA): an ellipsoid of the spot's own shape, three standard deviations wide and tilted as the
  spot is, from the moments of the spot in A3, row and column; along A3 it reaches at least 4.5 standard deviations and 2.5
  scan steps to each side, because the tails of real spots reach that far. The background is the mean of the shell out to
  4.5. Weak reflections take the shape of the strong ones around them on the panel, not their own, so that they are not
  biased. The sum is divided by the share of a Gaussian spot of that shape it holds (0.958 within 3 standard deviations).
  The 3 and 4.5 are settings.
  *Limit:* for a strong spot that sets its own region, the error of shape is about 18 % too small, because the region
  follows the counting noise (forward model with noise, 200 draws). It is not corrected.
- **3D Gaussian**: a tilted Gaussian on a flat background fitted out to 4.5 standard deviations (of the region of shape);
  the intensity is its volume, with the error of the fit. Its errors are right in the same test.
- **intArea**: DMCpy's method after pyzebra's int_area, with a window from three radii in 1/Å: the rocking curve summed above
  a straight background, so that results can be compared with point-detector processing.

DMCpy's other methods, **box**, **ellipsoid**, **profile** and **adaptive**, are under Settings ("other methods"), for checks;
chosen there, one of them is the method, and the table, the report and the title of an exported .int say which. With "all
methods" and "every method on selected" all seven are used. A window from the radii that leaves no background inside the scan
gives no intensity and the flag "noBackground". intArea and profile keep their number then only when the fitted line rests on
at least 3 steps beyond 2 fitted widths on each side of the peak; the result and the rocking curve say so. Where no
reflection is located in the files integrated together, adaptive takes the full box of the radii for every reflection, and
the report and the status line say so and name the files.

Real spots have wings that a Gaussian has not; the shell takes them as background. On the spots tried, shape held about
0.9 of a box large enough for the whole spot. A constant share cancels in the scale factor of a refinement.

## Tests

```
pytest
```

from the top folder of the repository (pytest.ini finds the tests and the package).

The ZEBRA tests use made-up files. DMCpy's tests of `DataFile` and `DataSet` need DMC's example files under `data/`,
which are not part of this repository; without them those tests fail.

## Credits

DMCpy is by Jakob Lass, Sam Moody and Øystein S. Fjellvåg. The first ZEBRA version of DMCpy (DMCpyZEBRA) was made by
Zeno Maesen. The flat-panel geometry, the loading and checks of ZEBRA files, the integration on the panel and the
graphical front end on ZEBRA are by Øystein S. Fjellvåg.

## License

GPL-3.0-or-later (see `LICENSE`); the files that come from DMCpy are MPL-2.0 (see `LICENSE-MPL-2.0`), as the SPDX line at the top of each file says.
