# SPDX-License-Identifier: MPL-2.0
"""zebragui, the graphical front end of DMCpyZEBRA.

    zebragui [data_folder]          after  pip install DMCpyZEBRA[gui]
    python -m DMCpyZEBRA.gui [data_folder]

`dmccore` holds what needs no Qt (catalogue of raw files, reachable
reflections, A3 coverage, peak refinement, measurement scripts); `dmc_gui`
holds the window. Importing this package imports neither, so that DMCpyZEBRA
itself never depends on Qt.
"""


def main(argv=None):
    """Open the GUI: what the command `zebragui [data_folder]` runs. Needs
    PyQt5 (pip install DMCpyZEBRA[gui])."""
    from DMCpyZEBRA.gui import dmc_gui
    return dmc_gui.main(argv)
