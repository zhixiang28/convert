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


def report(model, log, build, grid=True):
    """Size in mm and how many build-volume boxes the model spans."""
    to_mm = model['unit']['meters'] / 0.001
    lo, hi = bbox(model, to_mm)
    if not np.all(np.isfinite(lo)):
        return None
    size = hi - lo
    n = [max(1, math.ceil(size[i] / build[i] - 1e-9)) for i in range(3)]
    log('  Model size at actual size: %.0f x %.0f x %.0f mm (W x D x H), file units: %s'
        % (size[0], size[1], size[2], model['unit']['name']))
    if grid:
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


# ---------------------------------------------------------------- one file per part
def _safe(name, used):
    import re
    n = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', '_', name).strip(' ._') or 'part'
    n = n[:80]
    out, k = n, 2
    while out.lower() in used:
        out = '%s_%d' % (n, k)
        k += 1
    used.add(out.lower())
    return out


def _fits(size, build):
    """True if the part fits the build volume in some 90-degree orientation."""
    return all(a <= b + 1e-6 for a, b in zip(sorted(size), sorted(build)))


def _write_stl(groups, to_mm, path, label):
    count = 0
    with open(path, 'wb') as fh:
        fh.write(label.encode()[:80].ljust(80, b'\0'))
        fh.write(b'\0\0\0\0')
        for g in groups:
            P = np.frombuffer(g.pos, dtype=np.float64).reshape(-1, 3) * to_mm
            I = np.frombuffer(g.idx, dtype=np.uint32).reshape(-1, 3)
            for s in range(0, len(I), CHUNK):
                rec = _records(P[I[s:s + CHUNK]])
                fh.write(rec.tobytes())
                count += len(rec)
        fh.seek(80)
        fh.write(np.uint32(count).tobytes())
    return count


def write_parts(model, out_dir, base, mode, build, log):
    """mode 'object': one STL per Rhino object; 'layer': one STL per layer.
    Parts bigger than build (mm, any orientation) are cut into pieces that fit."""
    to_mm = model['unit']['meters'] / 0.001
    parts = {}
    for g in model['groups']:
        key = g.part if mode == 'object' else g.layer
        parts.setdefault(key, []).append(g)
    if not parts:
        log('  Nothing to save.')
        return []
    folder = os.path.join(out_dir, base + '_parts')
    os.makedirs(folder, exist_ok=True)
    used, rows, n_cut, n_fail = set(), [], 0, 0
    log('  Saving %d parts, one STL file each...' % len(parts))

    def order(k):
        return k if mode == 'layer' else (parts[k][0].layer, k[0])

    for i, key in enumerate(sorted(parts, key=order)):
        gs = parts[key]
        layer = gs[0].layer
        if mode == 'object':
            idx, oname = key
            leaf = layer.split('::')[-1]
            name = _safe('%s_%s' % (leaf, oname) if oname else '%s_%d' % (leaf, idx + 1), used)
        else:
            name = _safe(layer.replace('::', ' - '), used)
        lo, hi = bbox({'groups': gs}, to_mm)
        size = hi - lo
        if build is None or _fits(size, build):
            tris = _write_stl(gs, to_mm, os.path.join(folder, name + '.stl'), 'Rhino File Convertor part ' + name)
            rows.append((name + '.stl', layer, size, 'fits the printer' if build else '', tris))
        else:
            sub = {'groups': gs, 'unit': model['unit'], 'lines': []}
            pieces = cut(sub, folder, name, build, lambda m: None)
            if pieces:
                n_cut += 1
                rows.append((name + '_3dprint\\', layer, size, 'too big: cut into %d pieces' % len(pieces), sum(p[2] for p in pieces)))
            else:
                n_fail += 1
                rows.append((name, layer, size, 'NOT SAVED: far too big to cut (scale it down or check for stray geometry)', 0))
        if (i + 1) % 200 == 0:
            log('  parts saved: %d / %d' % (i + 1, len(parts)))

    with open(os.path.join(folder, 'parts.txt'), 'w', encoding='utf-8') as fh:
        fh.write('%s: one file per %s, actual size, millimetres\n' % (base, 'Rhino object' if mode == 'object' else 'layer'))
        if build:
            fh.write('Printer size: %g x %g x %g mm. A part "fits" if it fits in any 90-degree orientation;\n'
                     'bigger parts were cut into pieces (see the folder named after the part, and its pieces.txt).\n' % tuple(build))
        fh.write('\n%-50s %-30s %-28s %-12s %s\n' % ('file', 'layer', 'size W x D x H (mm)', 'triangles', 'note'))
        for f, layer, size, note, tris in rows:
            fh.write('%-50s %-30s %-28s %-12d %s\n' % (f, layer[:30], '%.1f x %.1f x %.1f' % tuple(size), tris, note))
    fit = len(rows) - n_cut - n_fail
    log('  %d parts saved to %s' % (len(rows), folder))
    if build:
        log('  %d fit the printer as they are, %d were too big and were cut into pieces%s.'
            % (fit, n_cut, (', %d were far too big to cut and were NOT saved' % n_fail) if n_fail else ''))
    failed = [r for r in rows if r[3].startswith('NOT SAVED')]
    for f, layer, size, note, tris in failed[:10]:
        log('    not saved: %s (layer %s), %.0f x %.0f x %.0f mm' % (f, layer, size[0], size[1], size[2]))
    if len(failed) > 10:
        log('    ... and %d more, see parts.txt' % (len(failed) - 10))
    log('  See parts.txt in that folder for every part and its size.')
    return rows


# ---------------------------------------------------------------- STL input
class _Group:  # same shape as rhino_to_sketchup.Group
    def __init__(self, layer, pos, idx, part=None):
        self.layer, self.mat, self.part = layer, None, part
        self.pos, self.idx = pos, idx

    @property
    def nverts(self):
        return len(self.pos) // 3


def _read_stl_triangles(path):
    size = os.path.getsize(path)
    with open(path, 'rb') as fh:
        head = fh.read(84)
    if len(head) == 84:
        n = int(np.frombuffer(head[80:84], '<u4')[0])
        if 84 + n * 50 == size:  # binary STL
            rec = np.fromfile(path, dtype=STL_REC, count=n, offset=84)
            return rec['v'].astype(np.float64)
    # ASCII STL: read every "vertex x y z" line
    import re
    pts = []
    num = re.compile(rb'^\s*vertex\s+(\S+)\s+(\S+)\s+(\S+)', re.I | re.M)
    with open(path, 'rb') as fh:
        data = fh.read()
    if not data.lstrip().lower().startswith(b'solid'):
        raise ValueError('This does not look like an STL file.')
    for m in num.finditer(data):
        pts.append((float(m.group(1)), float(m.group(2)), float(m.group(3))))
    if len(pts) < 3:
        raise ValueError('No triangles found in this STL file.')
    return np.array(pts[:len(pts) // 3 * 3], dtype=np.float64).reshape(-1, 3, 3)


def _components(idx, nverts):
    """Label connected pieces of a triangle mesh (vertices shared = connected)."""
    lab = np.arange(nverts, dtype=np.int64)
    a = np.concatenate([idx[:, 0], idx[:, 1]])
    b = np.concatenate([idx[:, 1], idx[:, 2]])
    while True:
        la, lb = lab[a], lab[b]
        mn = np.minimum(la, lb)
        new = lab.copy()
        np.minimum.at(new, la, mn)
        np.minimum.at(new, lb, mn)
        while True:  # pointer jumping
            nn = new[new]
            if np.array_equal(nn, new):
                break
            new = nn
        if np.array_equal(new, lab):
            return lab
        lab = new


def load_stl(path, by_part=False, log=print):
    """Read an STL (assumed millimetres) into the same model shape read_model returns.
    by_part: split it into its separate (unconnected) pieces."""
    tris = _read_stl_triangles(path)
    name = os.path.splitext(os.path.basename(path))[0]
    flat = tris.reshape(-1, 3)
    pos, inv = np.unique(flat, axis=0, return_inverse=True)  # merge the repeated corners
    idx = inv.reshape(-1, 3).astype(np.uint32)
    log('  %d triangles read (STL has no units: treated as millimetres)' % len(idx))
    groups = []
    if by_part and len(idx):
        lab = _components(idx, len(pos))
        tlab = lab[idx[:, 0]]
        order = np.argsort(tlab, kind='stable')
        tlab, idx = tlab[order], idx[order]
        cuts = np.flatnonzero(np.diff(tlab)) + 1
        for n, blk in enumerate(np.split(idx, cuts)):
            used, local = np.unique(blk, return_inverse=True)
            groups.append(_Group(name, np.ascontiguousarray(pos[used]).ravel(),
                                 local.reshape(-1, 3).astype(np.uint32), part=(n, 'part%d' % (n + 1))))
        log('  %d separate pieces found in the STL' % len(groups))
    else:
        groups.append(_Group(name, pos.ravel(), idx, part=(0, name)))
    return {'unit': {'name': 'millimeter', 'meters': 0.001, 'value': 2}, 'groups': groups, 'lines': [],
            'materials': {}, 'stats': {}, 'layerCount': 1}
