"""Shared product transactions, input identity and bounded processing helpers."""
from __future__ import annotations
import functools
import json
import os
import shutil
import tempfile
import time
import numpy as np


def file_stamp(path):
    """Metadata identity: no extra decoding/hashing of multi-GB source files."""
    st = os.stat(path)
    return [os.path.abspath(path), st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def model_stamp(folder):
    return [file_stamp(os.path.join(folder, n)) for n in ("cameras.bin", "images.bin")]


def require_points(points, title="Input"):
    if not len(points) or not np.isfinite(points).all():
        raise ValueError(f"{title} is empty or contains non-finite coordinates")


def region_checked(region):
    if region is None:
        return None
    v = np.asarray(region, float)
    if v.shape != (4,) or not np.isfinite(v).all() or v[2] <= v[0] or v[3] <= v[1]:
        raise ValueError("Region: maximum X/Y must exceed minimum X/Y")
    return v.tolist()


def remap_paths(value, old, new):
    if isinstance(value, dict):
        return {k: remap_paths(v, old, new) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [remap_paths(v, old, new) for v in value]
    if isinstance(value, str) and os.path.isabs(value):
        p, root = os.path.abspath(value), os.path.abspath(old)
        try:
            if os.path.commonpath([p, root]) == root:
                return os.path.normpath(os.path.join(new, os.path.relpath(p, root)))
        except ValueError:
            pass
    return value


def replace_output(source, destination):
    """Retry transient Windows sharing/access locks, never other I/O failures."""
    for attempt in range(7):
        try:
            os.replace(source, destination)
            return
        except OSError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 6:
                raise
            time.sleep(min(0.1 * 2**attempt, 1.0))


def publish_directory(stage, destination):
    """Same-volume rename with rollback; recover interrupted publication first."""
    previous = destination + ".previous"
    if os.path.exists(previous):
        if not os.path.exists(destination):
            replace_output(previous, destination)
        else:
            shutil.rmtree(previous)
    had_old = os.path.exists(destination)
    if had_old:
        replace_output(destination, previous)
    try:
        replace_output(stage, destination)
    except BaseException:
        if had_old:
            replace_output(previous, destination)
        raise
    if had_old:
        shutil.rmtree(previous, ignore_errors=True)


def product_transaction(function):
    """Build all dependent files together; a failed/cancelled run keeps the old set."""
    @functools.wraps(function)
    def run(cfg, *args, **kwargs):
        if cfg.get("input_warning") and not cfg.get("allow_stale"):
            raise ValueError("Outdated input: " + str(cfg["input_warning"]))
        target = os.path.abspath(cfg["out_dir"])
        os.makedirs(os.path.dirname(target), exist_ok=True)
        previous = target + ".previous"
        if os.path.exists(previous) and not os.path.exists(target):
            replace_output(previous, target)
        os.makedirs(target, exist_ok=True)
        stage = tempfile.mkdtemp(prefix=os.path.basename(target) + ".building-", dir=os.path.dirname(target))
        trial = dict(cfg, out_dir=stage, previous_dir=target)
        preserve_stage = False
        try:
            result = function(trial, *args, **kwargs)
            if cfg.get("input_warning"):
                result["input_warning"] = cfg["input_warning"]
            result = remap_paths(result, stage, target)
            for key in ("path", "height_path", "coverage_path"):
                if result.get(key):
                    from .geotiff import TiffReader
                    raster = os.path.join(stage, os.path.relpath(result[key], target))
                    with TiffReader(raster) as reader:
                        if not reader.levels:
                            raise ValueError(f"The new raster has no levels: {raster}")
            if os.path.isfile(os.path.join(stage, "info.json")):
                with open(os.path.join(stage, "info.json"), "w", encoding="utf-8") as fh:
                    json.dump(result, fh, indent=1)
            try:
                publish_directory(stage, target)
            except OSError as error:
                preserve_stage = True
                raise OSError(
                    f"Could not publish the completed product. Close applications using {target} "
                    f"and retry. Completed files were retained at {stage}. "
                    f"Previous output/backup: {target} / {previous}"
                ) from error
            return result
        finally:
            if not preserve_stage and os.path.isdir(stage):
                shutil.rmtree(stage, ignore_errors=True)
    return run


def raster_budget(width, height, bytes_per_cell=64, folder=None):
    from .memguard import require_available_bytes
    cells = int(width) * int(height)
    if width < 1 or height < 1:
        raise ValueError("Empty raster region")
    memory = cells * bytes_per_cell
    disk = cells * 8
    if folder and shutil.disk_usage(folder).free < disk:
        raise ValueError(f"Raster requires about {disk / 2**30:.2f} GiB free disk space")
    return {"cells": cells, "memory": memory, "disk": disk,
            "fits_ram": memory < require_available_bytes() * .65}


def vertex_blocks(path, block=500_000):
    """Stream binary PLY vertex records; source files are never memory-mapped."""
    from .plyio import vertex_layout
    with open(path, "rb") as fh:
        layout = vertex_layout(fh)
        if layout is not None:
            _head, dtype, count = layout
            for start in range(0, count, block):
                records = np.fromfile(fh, dtype=dtype, count=min(block, count-start))
                if len(records) != min(block, count-start):
                    raise ValueError("Truncated PLY vertex block")
                yield records
            return
    # ASCII PLY can be streamed without loading the whole cloud.
    import itertools
    from .plyio import read_header, is_list_property
    with open(path,"rb") as fh:
        header=read_header(fh)
        if header is None or header[1] is not None or not header[2] or header[2][0][0]!="vertex":
            raise ValueError("Large-cloud streaming requires binary or scalar ASCII PLY vertices first")
        _,count,properties=header[2][0]
        if any(p is None or is_list_property(p) for p in properties):
            raise ValueError("Unsupported PLY vertex layout")
        dtype=np.dtype(properties)
        step=min(block,65536)
        for start in range(0,count,step):
            lines=list(itertools.islice(fh,min(step,count-start)))
            if len(lines)!=min(step,count-start): raise ValueError("Truncated ASCII vertices")
            yield np.atleast_1d(np.loadtxt(lines,dtype=dtype))


def point_count(path):
    from .plyio import ply_counts
    return ply_counts(path)[0]


def bounds_from_ply(path):
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for v in vertex_blocks(path):
        xyz = np.column_stack([v["x"], v["y"], v["z"]])
        require_points(xyz)
        lo, hi = np.minimum(lo, xyz.min(0)), np.maximum(hi, xyz.max(0))
    if not np.isfinite(lo).all():
        raise ValueError("Input has no points")
    return lo, hi


def source_unit(georef):
    return "m" if georef else "model units"


def require_mesh(vertices,faces):
    require_points(vertices,"Mesh")
    f=np.asarray(faces)
    if f.ndim!=2 or f.shape[1]!=3 or not len(f):
        raise ValueError("Mesh must contain triangles")
    if not np.issubdtype(f.dtype,np.integer) or f.min()<0 or f.max()>=len(vertices):
        raise ValueError("Mesh contains invalid vertex indices")


def processing_crs(georef):
    """Return the actual Cartesian model CRS, including explicit local ENU."""
    if not georef: return ""
    if georef.get('coordinate_frame'):
        from .coordinates import enu_wkt
        return enu_wkt(georef['coordinate_frame'])
    reference=georef.get("crs") or ""
    from .georef import CRS
    try:
        parsed = CRS.parse(reference)
        if parsed.kind == 'utm':
            return f'EPSG:{parsed.epsg}'
        geographic=parsed.kind=="wgs84"
    except ValueError: geographic=georef.get("crs_kind")=="wgs84"
    if not geographic: return reference
    zone=georef.get("zone")
    if not zone:
        raise ValueError("Geographic references need their metric reconstruction zone before raster export")
    number,south=zone if isinstance(zone,(list,tuple)) else (zone,False)
    return f"EPSG:{(32700 if south else 32600)+int(number)}"


def publish_outputs(pairs, *, activate=None):
    """Publish a prepared set of files/directories; roll back on any failure.

    Backups use unique sibling names and rename operations, so large clouds are
    not copied a second time. All outputs must be fully prepared before entry.
    """
    import uuid
    token=uuid.uuid4().hex
    entries=[]
    for source,destination in pairs:
        source,destination=os.path.abspath(source),os.path.abspath(destination)
        if source==destination or not os.path.exists(source):
            raise ValueError("Invalid staged output")
        entries.append((source,destination,destination+".previous-"+token,os.path.exists(destination)))
    if len({entry[1] for entry in entries})!=len(entries):
        raise ValueError("Duplicate output destination")
    moved=[]; published=[]
    try:
        for source,destination,backup,exists in entries:
            if exists:
                replace_output(destination,backup)
                moved.append((destination,backup))
        for source,destination,backup,exists in entries:
            replace_output(source,destination)
            published.append((source,destination))
        if activate is not None:
            activate()
    except BaseException:
        for source,destination in reversed(published):
            replace_output(destination,source)
        for destination,backup in reversed(moved):
            replace_output(backup,destination)
        raise
    for _,_,backup,exists in entries:
        if exists:
            if os.path.isdir(backup): shutil.rmtree(backup,ignore_errors=True)
            else:
                try: os.remove(backup)
                except OSError: pass
