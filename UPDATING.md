# Installing a newer version

## Lens2Mesh 1.0.8 incremental Windows update

The [1.0.8 release](https://github.com/behdad-nayyerpour/Lens2Mesh/releases/tag/v1.0.8)
provides the source and an incremental Windows test updater for a matching
1.0.7 installation.

1. Save your project and close Lens2Mesh and any processing jobs.
2. Download and run `Lens2Mesh_Update_1.0.8.bat`. It works offline after download.
3. If prompted, choose the existing installation folder that contains `app`
   and `python`. The BAT verifies the baseline hashes, backs up the affected
   files, and prints the folder containing `ROLLBACK.bat`.
4. Reopen Lens2Mesh and check **Help > About** for version 1.0.8. To undo the
   update, close Lens2Mesh and run `ROLLBACK.bat` from the printed folder.

Use the complete Setup for a fresh installation or if the BAT reports a
baseline mismatch. The BAT targets application files and documentation.

The [updated PDF manual](photomesh/resources/manual/Lens2Mesh_1.0.8_Complete_User_Manual.pdf)
is a separate download. Page 126 covers Setup, the NVIDIA add-on, and the BAT.

The optional NVIDIA runtime is separate from the test update. ALIKED/LightGlue
can run on the CPU, and standard COLMAP GPU processing is included in the base
installer. The bundled English manual is available offline from **Help > User
Manual (PDF)**.

## Published complete installers

1. Download `Lens2Mesh_Setup_<version>.exe` from the
   [latest release](https://github.com/behdad-nayyerpour/Lens2Mesh/releases/latest).
2. Save your project and close the application.
3. Run Setup. For an existing EXE installation, use the same installation
   folder if prompted.
4. Launch the app and check **Help > About**.

The same complete offline Setup is used for both new installations and later
versions. It replaces the managed application, Python runtime, and bundled
tools. No separate Update EXE, ZIP extraction, Git, or system Python is needed.

Keep `.pmsx` projects, their result folders, and source photos **outside the
installation folder**. Setup does not delete those external files.
Keep a project backup before processing it with a newer version.

A matching `.exe.sha256` file is published with Setup. It verifies downloaded
file integrity; see [Installation](docs/installation.md#verify-a-download).

Developers running from source should follow the
[development guide](docs/development/README.md).
The retired Git updater and portable ZIP tooling are no longer distributed.
Existing portable users should install the complete Setup and open their projects
from their separate data folders.

## 1.0.4 marker and reference compatibility

Version 1.0.4 keeps existing project/result paths and survey coordinates. Marker
measurement edits are available on the original photographs and in Markers;
3D and orthophoto views display/select flags only.

Predicted locations and legacy unpinned placements without measurement provenance
remain visible, but are excluded from adjustment and error measurements until
pinned on the photographs or refined from image content. Confirm the same feature
on at least two different aligned photographs. Imported XYZ alone is insufficient.

The project-wide Use Photo GPS setting gates GPS use without excluding photos.
Turning it off does not undo an existing coordinate frame. Camera optimization
invalidates camera-derived products; rebuild dense/mesh/raster outputs as described
in the [user guide](docs/user-guide.md#rebuild-after-optimizing-cameras).

Project schema 2 and PhotoMesh reference XML 2.0 remain readable. New saves/exports
retain prediction/refinement provenance and marker status. Legacy reference XML,
text and CSV imports remain supported. Keep a separate project copy when older
application versions are still needed.

[Back to the main page](README.md)
