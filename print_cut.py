"""Cut a converted Rhino model into 3D-printable pieces at actual size.

The model is placed on a grid of boxes the size of the printer's build volume
(in millimetres). Triangles inside one box go to that piece; triangles that
cross a box wall are clipped exactly at the wall, so neighbouring pieces meet
with no gap or overlap. Each piece is saved as a binary STL in millimetres,
plus pieces.txt saying where every piece sits so they can be glued back
together.

Cut faces are left open (not capped). Bambu Studio / OrcaSlicer / PrusaSlicer
close small openings on import, or use "Fix model" if a piece is flagged.
"""
import math
import os

import numpy as np

STL_REC = np.dtype([('n', '<f4', (3,)), ('v', '<f4', (3, 3)), ('a', '<u2')])
CHUNK = 1_000_000  # triangles handled per step, keeps memory flat for huge models


def bbox(model, scale):
    lo = np.array([np.inf] * 3)
    hi = np.array([-np.inf] * 3)
    for g in model['groups']:
        if not len(g.pos):
            continue
        P = np.frombuffer(g.pos, dtype=np.float64).reshape(-1, 3)
        lo = np.minimum(lo, P.min(axis=0))
        hi = np.maximum(hi, P.max(axis=0))
    return lo * scale, hi * scale


def report(model, log, build):
    """Size in mm and how many build-volume boxes the model spans."""
    to_mm = model['unit']['meters'] / 0.001
    lo, hi = bbox(model, to_mm)
    if not np.all(np.isfinite(lo)):
        return None
    size = hi - lo
    n = [max(1, math.ceil(size[i] / build[i] - 1e-9)) for i in range(3)]
    log('  Model size at actual size: %.0f x %.0f x %.0f mm (W x D x H), file units: %s'
        % (size[0], size[1], size[2], model['unit']['name']))
    log('  At a %g x %g x %g mm print size that is a grid of %d x %d x %d = up to %d pieces'
        % (build[0], build[1], build[2], n[0], n[1], n[2], n[0] * n[1] * n[2]))
    return lo, size, n


def _split(poly, axis, value):
    """Split a convex polygon (list of 3-tuples) by the plane coord[axis] == value."""
    below, above = [], []
    m = len(poly)
    for i in range(m):
        a, b = poly[i], poly[(i + 1) % m]
        da, db = a[axis] - value, b[axis] - value
        if da < 0:
            below.append(a)
        else:
            above.append(a)
        if (da < 0) != (db < 0):
            t = da / (da - db)
            p = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)
            below.append(p)
            above.append(p)
    return below, above


def _clip(tri, origin, build, cmax):
    """Clip one triangle against the grid; yields (cell, polygon)."""
    (ax_, ay, az), (bx, by, bz), (cx, cy, cz) = tri
    ux, uy, uz, vx, vy, vz = bx - ax_, by - ay, bz - az, cx - ax_, cy - ay, cz - az
    nrm = (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)
    polys = [((0, 0, 0), [tuple(p) for p in tri])]
    for axis in range(3):
        out = []
        for cell, poly in polys:
            vals = [(p[axis] - origin[axis]) / build[axis] for p in poly]
            c0 = min(max(int(math.floor(min(vals))), 0), cmax[axis])
            c1 = min(max(int(math.floor(max(vals))), 0), cmax[axis])
            k = round(vals[0])
            if 0 < k <= cmax[axis] + 1 and all(abs(v - k) < 1e-7 for v in vals) and nrm[axis] > 0:
                c0 = c1 = k - 1  # lies on a cut plane facing up the axis: its solid is in the lower piece
            rest = poly
            for c in range(c0, c1 + 1):
                if c < c1:
                    piece, rest = _split(rest, axis, origin[axis] + (c + 1) * build[axis])
                else:
                    piece = rest
                if len(piece) >= 3:
                    nc = list(cell)
                    nc[axis] = c
                    out.append((tuple(nc), piece))
        polys = out
    return polys


def _records(tris):
    """tris: (n, 3, 3) float array in mm -> STL records."""
    tris = tris.astype(np.float32)
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.linalg.norm(nrm, axis=1)
    keep = ln > 1e-12
    tris, nrm, ln = tris[keep], nrm[keep], ln[keep]
    rec = np.zeros(len(tris), dtype=STL_REC)
    rec['n'] = nrm / ln[:, None]
    rec['v'] = tris
    return rec


def _fix_on_plane(P, It, ids, origin, b, n):
    """A face lying exactly on a cut plane (e.g. a wall at x = 500 mm with
    250 mm pieces) would land in the piece on the far side as a paper-thin
    sliver. Move it to the piece on the side its solid is on: faces point
    outward, so the solid is behind the face."""
    T = P[It]  # (m, 3, 3)
    nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    cell = np.stack([ids % n[0], (ids // n[0]) % n[1], ids // (n[0] * n[1])], axis=1)
    for ax in range(3):
        rel = (T[:, :, ax] - origin[ax]) / b[ax]
        on = np.all(np.abs(rel - cell[:, ax:ax + 1]) < 1e-7, axis=1) & (cell[:, ax] > 0) & (nrm[:, ax] > 0)
        cell[on, ax] -= 1
    return cell[:, 0] + n[0] * (cell[:, 1] + n[1] * cell[:, 2])


def cut(model, out_dir, base, build, log, info=None):
    to_mm = model['unit']['meters'] / 0.001
    if info is None:
        info = report(model, log, build)
    if info is None:
        log('  Nothing to cut.')
        return []
    origin, size, n = info
    total = n[0] * n[1] * n[2]
    if total > 5000:
        log('  That is too many pieces to cut sensibly (%d). Pick a bigger print size, or scale the model down in Rhino first.' % total)
        return []
    cmax = [k - 1 for k in n]
    folder = os.path.join(out_dir, base + '_3dprint')
    os.makedirs(folder, exist_ok=True)
    tmp = {}  # cell -> temp file path

    def name(c):
        return '%s_X%d_Y%d_Z%d' % (base, c[0] + 1, c[1] + 1, c[2] + 1)

    def emit(cell, rec):
        if not len(rec):
            return
        p = tmp.get(cell)
        if p is None:
            p = tmp[cell] = os.path.join(folder, name(cell) + '.part')
            open(p, 'wb').close()
        with open(p, 'ab') as fh:
            fh.write(rec.tobytes())

    b = np.array(build, dtype=np.float64)
    done, all_tris = 0, sum(len(g.idx) // 3 for g in model['groups'])
    clipped = 0
    for g in model['groups']:
        P = np.frombuffer(g.pos, dtype=np.float64).reshape(-1, 3) * to_mm
        I = np.frombuffer(g.idx, dtype=np.uint32).reshape(-1, 3)
        vc = np.clip(np.floor((P - origin) / b).astype(np.int64), 0, cmax)
        vid = vc[:, 0] + n[0] * (vc[:, 1] + n[1] * vc[:, 2])
        for s in range(0, len(I), CHUNK):
            It = I[s:s + CHUNK]
            tid = vid[It]
            same = (tid[:, 0] == tid[:, 1]) & (tid[:, 1] == tid[:, 2])
            # triangles fully inside one piece
            Is, ids = It[same], tid[same, 0]
            ids = _fix_on_plane(P, Is, ids, origin, b, n)
            order = np.argsort(ids, kind='stable')
            Is, ids = Is[order], ids[order]
            if len(ids):
                cuts = np.flatnonzero(np.diff(ids)) + 1
                for blk_I, blk_id in zip(np.split(Is, cuts), np.split(ids, cuts)):
                    k = int(blk_id[0])
                    cell = (k % n[0], (k // n[0]) % n[1], k // (n[0] * n[1]))
                    emit(cell, _records(P[blk_I]))
            # triangles crossing a cut: clip them at the piece walls
            cross = P[It[~same]]
            clipped += len(cross)
            per_cell = {}
            for tri in cross:
                for cell, poly in _clip(tri, origin, build, cmax):
                    lst = per_cell.setdefault(cell, [])
                    for j in range(1, len(poly) - 1):
                        lst.append((poly[0], poly[j], poly[j + 1]))
            for cell, lst in per_cell.items():
                emit(cell, _records(np.array(lst, dtype=np.float64)))
            done += len(It)
            log('  cutting: %d%%' % (100 * done // max(all_tris, 1)))

    # finish: add STL headers, write the assembly list
    pieces = []
    for cell in sorted(tmp, key=lambda c: (c[2], c[1], c[0])):
        part = tmp[cell]
        count = os.path.getsize(part) // STL_REC.itemsize
        stl = part[:-5] + '.stl'
        with open(stl, 'wb') as out, open(part, 'rb') as src:
            out.write(('Rhino File Convertor piece %s' % name(cell)).encode()[:80].ljust(80, b'\0'))
            out.write(np.uint32(count).tobytes())
            while True:
                buf = src.read(1 << 24)
                if not buf:
                    break
                out.write(buf)
        os.remove(part)
        pieces.append((cell, stl, count))

    with open(os.path.join(folder, 'pieces.txt'), 'w', encoding='utf-8') as fh:
        fh.write('%s cut for 3D printing at actual size (millimetres)\n' % base)
        fh.write('Whole model: %.1f x %.1f x %.1f mm. Piece size: %g x %g x %g mm. Grid: %d x %d x %d.\n'
                 % (size[0], size[1], size[2], build[0], build[1], build[2], n[0], n[1], n[2]))
        fh.write('X = left to right, Y = front to back, Z = bottom to top (1 = first).\n')
        fh.write('Each piece keeps its real position, so loading them all into the slicer\n'
                 'together without moving them shows the whole model assembled.\n\n')
        fh.write('%-40s %-12s %s\n' % ('piece', 'triangles', 'covers (mm from the model corner)'))
        for cell, stl, count in pieces:
            x0, y0, z0 = (cell[i] * build[i] for i in range(3))
            fh.write('%-40s %-12d X %g-%g  Y %g-%g  Z %g-%g\n' % (
                os.path.basename(stl), count, x0, min(x0 + build[0], size[0]),
                y0, min(y0 + build[1], size[1]), z0, min(z0 + build[2], size[2])))
    log('  %d pieces written to %s (%d triangles were cut at piece walls)' % (len(pieces), folder, clipped))
    log('  See pieces.txt in that folder for where each piece goes.')
    return pieces
