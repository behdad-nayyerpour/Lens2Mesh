"""Reproductions for terrain loss and failures while publishing completed products."""
from pathlib import Path
import os

import numpy as np
import pytest

from photomesh import dense, mesh, ortho, pcfilter, plyio, tasks, workflow


def terrain():
    # Local metres, Z up. Two sloped banks separate the flat bed from the platforms.
    x, y = np.meshgrid(np.arange(9), np.arange(9))
    z = np.minimum(0, np.maximum(-2, np.abs(x - 4) - 3))
    points = np.column_stack((x.ravel(), y.ravel(), z.ravel())).astype(float)
    corners = (y[:-1, :-1] * 9 + x[:-1, :-1]).ravel()
    faces = np.vstack((np.column_stack((corners, corners+1, corners+10)),
                       np.column_stack((corners, corners+10, corners+9))))
    return points, faces


def test_platform_and_channel_survive_selected_cleanup(tmp_path):
    folder = tmp_path / "زمین survey"
    folder.mkdir()
    points, faces = terrain()
    cloud, _ = pcfilter.filter_cloud({"xyz": points}, {}, log=lambda *_: None)
    np.testing.assert_equal(cloud["xyz"], points)
    raw = str(folder / "delaunay.ply")
    plyio.save_ply(raw, points, faces=faces)
    out = str(folder / "model.ply")
    cfg = dict(source="Depth maps", delaunay_ply=raw, out=out, tmp=str(folder/"stage.ply"),
               min_component_faces=5, min_component=.01)
    mesh.build_mesh(cfg)
    model = plyio.load_ply(out)
    assert len(model["faces"]) == len(faces)
    # Same arrays used by the viewer and the mesh orthophoto sampler.
    samples = ortho.Surface(model["points"], model["faces"]).heights(
        np.array([0.4, 4.25, 7.75]), np.array([3.5, 3.5, 3.5]))
    np.testing.assert_allclose(samples, [0, -2, 0], atol=1e-5)
    from photomesh.geotiff import TiffReader
    dem = ortho.build_dem(dict(source="Mesh", mesh=out, out_dir=str(folder/"dem"), pixel_size=.5,
                               region=[0, 0, 8, 8], georef={"offset": [0, 0, 0]},
                               interpolation="Disabled"))
    with TiffReader(dem["path"]) as reader:
        np.testing.assert_allclose(reader.read_level(0)[8, [0, 8, 15], 0], [0, -2, 0], atol=1e-5)
    with pytest.raises(RuntimeError, match="no faces"):
        mesh.build_mesh(dict(cfg, min_component_faces=200))
    assert plyio.ply_counts(out) == (len(points), len(faces))


def test_truncated_cloud_keeps_maps_and_previous_cloud(tmp_path, monkeypatch):
    points, _ = terrain()
    src, dst = tmp_path / "fused.ply", tmp_path / "point_cloud.ply"
    pcfilter.write_cloud(src, points)
    pcfilter.write_cloud(dst, points[:4])
    old = dst.read_bytes()
    def truncate(path, *_args, **_kwargs):
        Path(path).write_bytes(src.read_bytes()[:-1])
    monkeypatch.setattr(pcfilter, "write_cloud", truncate)
    with pytest.raises(ValueError, match="cloud"):
        tasks.cmd_filter_cloud(dict(input=str(src), output=str(dst)))
    assert dst.read_bytes() == old
    dst.write_bytes(src.read_bytes()[:-1])
    cache = tmp_path / "stereo/depth_maps/image.geometric.bin"
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"cached")
    assert dense.remove_depth_maps(str(tmp_path)) == (0, 0)
    assert cache.read_bytes() == b"cached"


def test_truncated_triangle_keeps_previous_mesh(tmp_path):
    points, faces = terrain()
    source, dest = tmp_path/"candidate.ply", tmp_path/"model.ply"
    plyio.save_ply(dest, points, faces=faces)
    previous = dest.read_bytes()
    source.write_bytes(previous[:-1])
    with pytest.raises(RuntimeError, match="incomplete"):
        mesh.commit_mesh(source, dest)
    assert dest.read_bytes() == previous
    source.write_bytes(previous)
    assert mesh.commit_mesh(source, dest) == (len(points), len(faces))


def test_missing_height_raster_prevents_replacement(tmp_path):
    from photomesh import geotiff
    root = tmp_path/"orthomosaic"
    root.mkdir()
    (root/"old").write_bytes(b"usable")
    @workflow.product_transaction
    def build(cfg):
        stage = Path(cfg["out_dir"])
        raster = str(stage/"image.tif")
        writer = geotiff.TiledTiffWriter(raster, [(4,4)], 1, np.float32, 16, "Deflate")
        writer.write_block(0,0,0,np.zeros((4,4,1),np.float32))
        writer.close()
        return {"path": raster, "height_path": str(stage/"height.tif")}
    with pytest.raises((OSError, ValueError), match="height"):
        build({"out_dir": str(root)})
    assert (root/"old").read_bytes() == b"usable"


def test_mixed_polygon_surface_visible_in_viewer_and_mesh_sampler(tmp_path):
    # A concave L-shaped platform above a separate triangular bed.
    path = tmp_path / "survey.ply"
    path.write_text("ply\nformat ascii 1.0\nelement vertex 9\nproperty float x\n"
                    "property float y\nproperty float z\nelement face 2\n"
                    "property list uchar int vertex_indices\nend_header\n"
                    "0 0 0\n2 0 0\n2 1 0\n1 1 0\n1 2 0\n0 2 0\n"
                    "3 0 -2\n4 0 -2\n3 1 -2\n6 0 1 2 3 4 5\n3 6 7 8\n")
    data = plyio.load_ply(path)
    assert data["faces"] is not None and len(data["faces"]) == 5
    from photomesh.texture import read_mesh
    points, faces = read_mesh(str(path))
    heights = ortho.Surface(points, faces).heights(
        np.array([.3, 1.6, 1.6, 3.2]), np.array([1.6, .3, 1.6, .2]))
    np.testing.assert_allclose(heights, [0, 0, np.nan, -2], atol=1e-5)


def test_alignment_gate_requires_exported_points(tmp_path):
    from photomesh import colmap_io
    from test_dense_mesh_gcp import synthetic_model
    model = synthetic_model(n_img=5, n_pts=80)
    folder = str(tmp_path / "sparse")
    colmap_io.write_model(folder, model)
    path = tmp_path / "tie points.ply"
    cfg = dict(model=folder, tie_points=str(path))
    with pytest.raises(ValueError, match="resume alignment"):
        tasks.cmd_validate_model(cfg)
    plyio.save_ply(path, model.points.xyz[:-1])
    with pytest.raises(ValueError, match="expected"):
        tasks.cmd_validate_model(cfg)
    plyio.save_ply(path, model.points.xyz)
    tasks.cmd_validate_model(cfg)


def test_statistics_rename_failure_rolls_back_cloud(tmp_path, monkeypatch):
    points, _ = terrain()
    src, dst = tmp_path/"fused.ply", tmp_path/"point_cloud.ply"
    stats = tmp_path/"filter_stats.json"
    pcfilter.write_cloud(src, points)
    pcfilter.write_cloud(dst, points[:4])
    old_cloud = dst.read_bytes()
    stats.write_bytes(b"{}")
    replace = workflow.replace_output
    def locked(source, target):
        if Path(target) == stats and Path(source).name == "filter_stats.json":
            raise PermissionError("statistics file locked")
        replace(source, target)
    monkeypatch.setattr(workflow, "replace_output", locked)
    with pytest.raises(PermissionError, match="locked"):
        tasks.cmd_filter_cloud(dict(input=str(src), output=str(dst)))
    assert dst.read_bytes() == old_cloud and stats.read_bytes() == b"{}"
    monkeypatch.setattr(workflow, "replace_output", replace)
    tasks.cmd_filter_cloud(dict(input=str(src), output=str(dst)))
    np.testing.assert_equal(pcfilter.read_cloud(dst)["xyz"], points)


def test_offline_photo_preserves_dense_cache(tmp_path):
    from photomesh import colmap_io
    from test_dense_mesh_gcp import synthetic_model
    model = synthetic_model()
    colmap_io.write_model(str(tmp_path/"sparse/0"), model)
    photos = tmp_path/"photos"
    photos.mkdir()
    for im in model.images.values():
        (photos/im.name).write_bytes(b"input")
    dense.dense_steps("colmap", str(tmp_path), {}, str(photos))
    maps = tmp_path/"dense/stereo/depth_maps"
    maps.mkdir(parents=True)
    finished = maps/"finished.geometric.bin"
    finished.write_bytes(b"cached")
    original_marker = (tmp_path/"dense/workspace.json").read_bytes()
    (photos/im.name).unlink()
    with pytest.raises(OSError, match="Relink"):
        dense.dense_steps("colmap", str(tmp_path), {}, str(photos))
    assert finished.read_bytes() == b"cached"
    assert (tmp_path/"dense/workspace.json").read_bytes() == original_marker


@pytest.mark.skipif(os.name != "nt", reason="Windows file sharing")
def test_locked_cloud_on_long_windows_path_can_be_retried(tmp_path):
    folder = tmp_path
    while len(str(folder)) < 265:
        folder /= "résultats terrain"
    folder.mkdir(parents=True)
    src, dst = folder/"fusion.ply", folder/"cloud.ply"
    points, _ = terrain()
    pcfilter.write_cloud(src, points)
    pcfilter.write_cloud(dst, points[:4])
    stats = folder/"filter_stats.json"
    stats.write_text("{}")
    old = dst.read_bytes()
    with dst.open("rb"), pytest.raises(PermissionError):
        tasks.cmd_filter_cloud({"input": str(src), "output": str(dst)})
    assert old == dst.read_bytes() and stats.read_text() == "{}"
    tasks.cmd_filter_cloud({"input": str(src), "output": str(dst)})
    assert dense.ply_vertex_count(dst) == len(points)


@pytest.mark.parametrize("locked", [False, True])
def test_unidentified_dense_images_are_never_reused(tmp_path, locked, monkeypatch):
    import shutil
    folder = tmp_path/"dense"
    images = folder/"images"
    images.mkdir(parents=True)
    old_photo = images/"old.jpg"
    old_photo.write_bytes(b"unidentified")
    if locked:
        remove = shutil.rmtree
        def refuse(path, *args, **kwargs):
            if Path(path) == images:
                if not kwargs.get("ignore_errors"):
                    raise PermissionError("image held open")
                return
            return remove(path, *args, **kwargs)
        monkeypatch.setattr(shutil, "rmtree", refuse)
        with pytest.raises(OSError, match="images"):
            dense.dense_steps("colmap", str(tmp_path), {}, str(tmp_path/"photos"))
        assert old_photo.exists() and not (folder/"workspace.json").exists()
    else:
        dense.dense_steps("colmap", str(tmp_path), {}, str(tmp_path/"photos"))
        assert not old_photo.exists()
