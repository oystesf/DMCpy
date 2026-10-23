# SPDX-License-Identifier: MPL-2.0
"""dmcgui, the graphical front end of DMCpy.

    dmcgui [data_folder]            after  pip install DMCpy[gui]
    python -m DMCpy.gui [data_folder]

`dmccore` holds what needs no Qt (catalogue of raw files, reachable
reflections, A3 coverage, peak refinement, measurement scripts); `dmc_gui`
holds the window. Importing this package imports neither, so that DMCpy
itself never depends on Qt.
"""


def main(argv=None):
    """Open the DMC GUI: what the command `dmcgui [data_folder]` runs. Needs
    PyQt5 (pip install DMCpy[gui])."""
    from DMCpy.gui import dmc_gui
    return dmc_gui.main(argv)
