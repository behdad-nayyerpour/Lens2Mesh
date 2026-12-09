# Lens2Mesh

**Version 1.0.8.** Fixes mesh surface loss, validates reconstruction outputs before
replacing previous results, and improves dense processing retries. See the
[1.0.8 release notes](docs/releases/1.0.8.md).

Lens2Mesh is a desktop photogrammetry application for processing aerial and terrestrial
imagery locally, without a cloud service. It is available at no charge for
personal and educational non-commercial use under the [project license](LICENSE).

Built with Python and PySide6, it uses COLMAP for photo alignment and dense
reconstruction, alongside application code for project management, visualization,
and surveying workflows.

**[Latest Windows Setup](https://github.com/behdad-nayyerpour/Lens2Mesh/releases/latest)** ·
[User guide](docs/user-guide.md) · [Installation](docs/installation.md) ·
[Changelog](CHANGES.md) · [License](LICENSE) ·
[Report a problem](https://github.com/behdad-nayyerpour/Lens2Mesh/issues/new?template=bug_report.md)

## License

Personal projects, learning, non-commercial teaching and academic research are
permitted under the [Lens2Mesh license](LICENSE). Commercial use requires
prior written permission, including company evaluations, business workflows,
client projects and paid services. Contact the project owner through
[GitHub](https://github.com/behdad-nayyerpour) for separate permission.
Third-party components retain their respective licenses.

## Screenshots

Lens2Mesh displaying the textured 3D model of the Odm_Wietrznia project,
reconstructed from 225 aerial photographs, in Dark and Light themes.
The Project panel is on the left and photo thumbnails are on the right.
These are actual application screenshots supplied by the project owner.
See [image attribution and license](SCREENSHOT-LICENSE.txt).

**Dark theme**

![Lens2Mesh in Dark theme displaying the textured Odm_Wietrznia model](screenshot.png)

**Light theme**

![Lens2Mesh in Light theme displaying the textured Odm_Wietrznia model](screenshot-light.png)

## Install

Download `Lens2Mesh_Setup_<version>.exe` and its SHA-256 checksum from
[Releases](https://github.com/behdad-nayyerpour/Lens2Mesh/releases/latest).
Version 1.0.8 is available as source and as an incremental test update for a
matching 1.0.7 Windows installation. See [Updating](UPDATING.md).
The offline installer includes Python, required packages, COLMAP and the
compatible legacy GLOMAP engine. A separate Python or Git installation is not
needed. Close the application before installing. Setup supports fresh installs
and upgrades and offers destination selection.
The optional `Lens2Mesh_NeuralGPU_Addon_<version>.exe` enables NVIDIA acceleration for
ALIKED/LightGlue; those methods use CPU without it. The base Setup retains standard
COLMAP GPU processing and all offline models. Install the add-on with Lens2Mesh
closed, into the same folder. No CUDA Toolkit installation is needed.
Keep projects, processing results, and original photos outside the installation folder.
Open the bundled English manual from Help or download the [updated 1.0.8 PDF](photomesh/resources/manual/Lens2Mesh_1.0.8_Complete_User_Manual.pdf).
See [installation and requirements](docs/installation.md) and [updating](UPDATING.md).

## Main features

- Photo alignment with COLMAP, integrated global mapping, and legacy-engine fallback.
- Optional offline SIFT/LightGlue or ALIKED/LightGlue matching; SIFT remains the default.
- Dense point clouds, filtering, meshes, textures, and tiled 3D models.
- Ground control and check points, camera optimization, and error reports.
- Explicit coordinate/height references, optional GPS constraints and camera-model calibration.
- Ground/non-ground classification, class display, ground-only DTM and streaming LAS/LAZ.
- Survey > Cross Section in a bottom panel, live drawing and endpoint/midpoint editing.
- Orthomosaic and DEM generation with georeferenced raster export.
- Mesh contour export to DXF with `minor` and `major` layers.
- Import and export of survey shapes and common 3D formats.
- Local processing without a cloud service.

Dense reconstruction from depth maps requires an NVIDIA GPU and a compatible
CUDA build of COLMAP. Alignment and mesh generation from existing point clouds
can run on the CPU. The 3D viewer requires an OpenGL-capable driver.

## Quick start

1. Save a new project outside the application installation folder.
2. Choose **Project > Add Photos...** or **Add Photo Folder...**.
3. Run **Align Photos...**, then inspect the cameras and tie points.
4. Add ground control and optimize cameras when required.
5. Run **Build Point Cloud...**, **Build Mesh...**, and the required texture,
   DEM, or orthomosaic steps.
6. Use **Export** to save your deliverables.

For settings, marker editing, rebuilding after camera optimization, and contours,
see the [user guide](docs/user-guide.md).

## Documentation

| I want to... | Read |
|---|---|
| Install, check requirements, or move a project | [Installation](docs/installation.md) |
| Install a newer release | [Updating](UPDATING.md) |
| Process photos and export results | [User guide](docs/user-guide.md) |
| Diagnose a failed step | [Troubleshooting](docs/troubleshooting.md) |
| Run the source or contribute | [Development](docs/development/README.md) |
| Understand the processing pipeline and benchmarks | [Architecture and performance](docs/development/architecture.md) |
| Build the Windows installer | [Release guide](packaging/RELEASE.md) |
| Review changes by version | [Changelog](CHANGES.md) |


## Project

Lens2Mesh uses [COLMAP](https://colmap.github.io/) for reconstruction,
with the application's `fastpipe` orchestration pipeline and a Python/PySide6
interface using pyqtgraph.

Optional components include LightGlue and ALIKED for local feature matching,
and [GLOMAP](https://github.com/colmap/glomap) for compatible legacy workflows.
Third-party components retain their respective licenses.

Lens2Mesh is an independent project and is not affiliated with or endorsed
by Agisoft. See [project notes and third-party components](docs/development/project-notes.md)
for interface references and component information.
