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


def _clip(tri, edges):
    """Clip one triangle against the grid. edges[axis] holds the cut positions along that axis.
    Yields (cell, polygon). A triangle lying exactly on a cut goes to the piece its solid is in
    (faces point outward, so the solid is behind the face)."""
    (ax_, ay, az), (bx, by, bz), (cx, cy, cz) = tri
    ux, uy, uz, vx, vy, vz = bx - ax_, by - ay, bz - az, cx - ax_, cy - ay, cz - az
    nrm = (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)
    polys = [((0, 0, 0), [tuple(p) for p in tri])]
    for axis in range(3):
        E = edges[axis]
        out = []
        for cell, poly in polys:
            vals = [p[axis] for p in poly]
            lo, hi = min(vals), max(vals)
            c0 = int(np.searchsorted(E, lo, 'right'))
            c1 = int(np.searchsorted(E, hi, 'right'))
            if hi - lo < 1e-6 and len(E):
                j = int(np.argmin(np.abs(E - lo)))
                if abs(E[j] - lo) < 1e-6:  # lies on a cut: facing up the axis -> piece below, else above
                    c0 = c1 = j if nrm[axis] > 0 else j + 1
            rest = poly
            for c in range(c0, c1 + 1):
                if c < c1:
                    piece, rest = _split(rest, axis, E[c])
                else:
                    piece = rest
                if len(piece) >= 3:
                    nc = list(cell)
                    nc[axis] = c
                    out.append((tuple(nc), piece))
        polys = out
    return polys


def _sliding_min(a, w):
    """m[j] = min(a[max(0, j - w) .. j]) and where it is, by doubling (no Python loop over a)."""
    m, arg = a.copy(), np.arange(len(a))
    span = 1
    while span <= w:
        step = min(span, w + 1 - span)
        sh_m = np.concatenate([np.full(step, np.inf), m[:-step]])
        sh_a = np.concatenate([np.zeros(step, np.int64), arg[:-step]])
        better = sh_m < m
        m, arg = np.where(better, sh_m, m), np.where(better, sh_a, arg)
        span += step
    return m, arg


def _cut_positions(groups, to_mm, origin, size, build, n):
    """Cut positions per axis. No piece is bigger than the printer; within that, the cuts are
    placed where they cross the least of the model (fewest faces), so seams land in gaps and thin
    spots instead of through the middle of solid parts. Each cut is then nudged into the widest
    gap between mesh corners, so it does not graze a corner or run along a face."""
    edges = []
    for ax in range(3):
        if n[ax] < 2:
            edges.append(np.zeros(0))
            continue
        lo_t, hi_t, coords = [], [], []
        for g in groups:
            P = np.asarray(g.pos, dtype=np.float64).reshape(-1, 3)[:, ax] * to_mm
            I = np.asarray(g.idx, dtype=np.int64).reshape(-1, 3)
            v = P[I]
            lo_t.append(v.min(1))
            hi_t.append(v.max(1))
            coords.append(P)
        lo_t, hi_t = np.sort(np.concatenate(lo_t)), np.sort(np.concatenate(hi_t))
        coords = np.sort(np.concatenate(coords))
        B = build[ax] - 2.0  # 1 mm each side for the corner nudge
        h = max(0.5, min(2.0, size[ax] / 4000))
        xs = origin[ax] + np.arange(0, size[ax] + h, h)
        cost = (np.searchsorted(lo_t, xs) - np.searchsorted(hi_t, xs)).astype(np.float64)
        cost += 1e-6 * np.arange(len(xs)) % 1  # stable ties
        W = int(B / h)
        wmin = max(1, int(0.25 * B / h))  # no sliver pieces
        k = n[ax] - 1
        INF = np.inf
        dp = np.full(len(xs), INF)
        dp[0] = 0.0
        back = []
        ok = True
        for st in range(k):
            m, arg = _sliding_min(np.concatenate([np.full(wmin, INF), dp])[:len(dp)], W - wmin)
            arg = arg - wmin
            nd = cost + m
            nd[0] = INF
            back.append(arg)
            dp = nd
        end = len(xs) - 1
        tail = np.arange(len(xs))
        dp[(end - tail) > W] = INF
        if not np.isfinite(dp).any():
            ok = False
        if ok:
            j = int(np.argmin(dp))
            pos = []
            for st in range(k - 1, -1, -1):
                pos.append(j)
                j = int(back[st][j])
            pos = xs[np.array(pos[::-1])]
        else:  # fall back to even spacing
            pos = origin[ax] + np.arange(1, n[ax]) * size[ax] / n[ax]
        E = []
        for c in pos:
            room = 1.0
            lo, hi = np.searchsorted(coords, [c - room, c + room])
            pts = np.concatenate([[c - room], coords[lo:hi], [c + room]])
            gaps = np.diff(pts)
            mid = (pts[:-1] + pts[1:]) / 2
            best = np.lexsort((np.abs(mid - c), -np.round(gaps, 4)))[0]
            E.append(float(mid[best]))
        edges.append(np.array(E))
    return edges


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


def _piece_on_bed(T, build):
    """Lay one cut piece (triangle soup) flat on its biggest flat side, sitting on z = 0 at the
    origin. If lying flat would not fit the printer, keep its turn and just set it on the bed."""
    P = T.reshape(-1, 3)
    Q = lay_flat(P, np.arange(len(P)).reshape(-1, 3), build)
    if np.any(Q.max(0) > np.asarray(build, float) + 1e-6):
        Q = P - P.min(0)
    return Q.reshape(-1, 3, 3)


def cut(model, out_dir, base, build, log, info=None, close=True, flat=False):
    to_mm = model['unit']['meters'] / 0.001
    if info is None:
        info = report(model, log, build)
    if info is None:
        log('  Nothing to cut.')
        return []
    origin, size, n = info
    total = n[0] * n[1] * n[2]
    if total > 5000:  # big grid: count only the blocks that hold geometry (most are empty air)
        occ = set()
        for g in model['groups']:
            P = np.asarray(g.pos, dtype=np.float64).reshape(-1, 3) * to_mm
            c = np.clip(np.floor((P - origin) / np.asarray(build, float)).astype(np.int64), 0, np.array(n) - 1)
            occ.update(np.unique(c[:, 0] + n[0] * (c[:, 1] + n[1] * c[:, 2])).tolist())
        log('  %d of the %d grid blocks hold part of the model.' % (len(occ), total))
        if len(occ) > 60000:
            log('  That is too many pieces to cut sensibly (%d). Pick a bigger print size, or scale the model down in Rhino first.' % len(occ))
            return []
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

    n = [max(n[a], int(math.ceil(size[a] / (build[a] - 2.0 - 1e-9))) if size[a] > build[a] - 2.0 else n[a])
         for a in range(3)]
    edges = _cut_positions(model['groups'], to_mm, origin, size, build, n)
    # work relative to the model corner: far from 0,0,0 the float32 piece files cannot hold the
    # cut-face corners apart, which tears small holes in the caps
    shift = np.asarray(origin, dtype=np.float64)
    edges = [np.asarray(e, dtype=np.float64) - shift[a] for a, e in enumerate(edges)]
    done, all_tris = 0, sum(np.asarray(g.idx).size // 3 for g in model['groups'])
    clipped = 0
    last_pct = [-1]
    caps_made = [0, 0]  # cut faces filled, cross-section outlines that did not close
    for g in model['groups']:
        P = np.frombuffer(g.pos, dtype=np.float64).reshape(-1, 3) * to_mm - shift
        I = np.frombuffer(g.idx, dtype=np.uint32).reshape(-1, 3)
        for ax in range(3):  # corners a hair off a cut go exactly onto it (no micro slivers)
            if len(edges[ax]):
                j = np.clip(np.searchsorted(edges[ax], P[:, ax]), 1, len(edges[ax])) - 1
                for jj in (j, np.minimum(j + 1, len(edges[ax]) - 1)):
                    near = np.abs(P[:, ax] - edges[ax][jj]) < 1e-3
                    P[near, ax] = edges[ax][jj][near]
        vc = np.stack([np.searchsorted(edges[ax], P[:, ax], 'right') for ax in range(3)], axis=1)
        vid = vc[:, 0] + n[0] * (vc[:, 1] + n[1] * vc[:, 2])
        for s in range(0, len(I), CHUNK):
            It = I[s:s + CHUNK]
            tid = vid[It]
            same = (tid[:, 0] == tid[:, 1]) & (tid[:, 1] == tid[:, 2])
            # triangles fully inside one piece
            Is, ids = It[same], tid[same, 0]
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
                for cell, poly in _clip(tri, edges):
                    lst = per_cell.setdefault(cell, [])
                    for j in range(1, len(poly) - 1):
                        lst.append((poly[0], poly[j], poly[j + 1]))
            for cell, lst in per_cell.items():
                emit(cell, _records(np.array(lst, dtype=np.float64)))
            done += len(It)
            pct = 100 * done // max(all_tris, 1)
            if pct != last_pct[0]:
                last_pct[0] = pct
                log('  cutting: %d%%' % pct)

        if close:  # fill the faces each cut opened, so every piece is a closed solid
            lo_g, hi_g = P.min(0), P.max(0)
            for axis in range(3):
                for k in range(1, n[axis]):
                    if not lo_g[axis] < edges[axis][k - 1] < hi_g[axis]:
                        continue  # this cut does not pass through this part
                    loops, broken = _section_loops(P, I.astype(np.int64), axis, edges[axis][k - 1])
                    caps_made[1] += broken
                    if not loops:
                        continue
                    T = _fill_section(loops, axis)
                    if not len(T):
                        continue
                    per_cell = {}
                    for side in (T, T[:, ::-1]):  # facing +axis closes the piece below, -axis the piece above
                        for tri in side:
                            for cell, poly in _clip(tri, edges):
                                lst = per_cell.setdefault(cell, [])
                                for j in range(1, len(poly) - 1):
                                    lst.append((poly[0], poly[j], poly[j + 1]))
                    for cell, lst in per_cell.items():  # (a piece wholly inside the model is made of caps only)
                        emit(cell, _records(np.array(lst, dtype=np.float64)))
                        caps_made[0] += 1

    # finish: close the cut faces, add STL headers, write the assembly list
    pieces = []
    for cell in sorted(tmp, key=lambda c: (c[2], c[1], c[0])):
        part = tmp[cell]
        T = np.fromfile(part, dtype=STL_REC)['v'].astype(np.float64)
        if close:  # make cap and side corners meet exactly
            T = fix_t_junctions(T)
        if flat and len(T):  # each piece on the bed on its own biggest flat side
            T = _piece_on_bed(T, build)
        elif len(T):
            T = T + shift  # back to its real position
        _records(T).tofile(part)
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
        fh.write('Whole model: %.1f x %.1f x %.1f mm. Printer: %g x %g x %g mm. Grid: %d x %d x %d '
                 '(pieces about %.0f x %.0f x %.0f mm).\n'
                 % (size[0], size[1], size[2], build[0], build[1], build[2], n[0], n[1], n[2],
                    size[0] / n[0], size[1] / n[1], size[2] / n[2]))
        fh.write('X = left to right, Y = front to back, Z = bottom to top (1 = first).\n')
        if flat:
            fh.write('Each piece is laid flat on the print bed; the list below says which part of\n'
                     'the model each one covers, for putting them back together.\n\n')
        else:
            fh.write('Each piece keeps its real position, so loading them all into the slicer\n'
                     'together without moving them shows the whole model assembled.\n\n')
        fh.write('%-40s %-12s %s\n' % ('piece', 'triangles', 'covers (mm from the model corner)'))
        for cell, stl, count in pieces:
            rng = []
            for i in range(3):
                lo = 0 if cell[i] == 0 else edges[i][cell[i] - 1]
                hi = size[i] if cell[i] >= len(edges[i]) else edges[i][cell[i]]
                rng += [round(lo, 1), round(hi, 1)]
            fh.write('%-40s %-12d X %g-%g  Y %g-%g  Z %g-%g\n' % ((os.path.basename(stl), count) + tuple(rng)))
    log('  %d pieces written to %s (%d triangles were cut at piece walls)' % (len(pieces), folder, clipped))
    if close:
        log('  %d cut faces were filled so the pieces are closed solids%s.' % (
            caps_made[0], ('; %d cross-sections were not closed loops and were left open' % caps_made[1]) if caps_made[1] else ''))
    else:
        log('  The cut faces were left open (tick "Make every part a closed, filled solid" to close them).')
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


def _part_mesh(gs, to_mm):
    Ps, Is, base = [], [], 0
    for g in gs:
        P = np.asarray(g.pos, dtype=np.float64).reshape(-1, 3) * to_mm
        I = np.asarray(g.idx).reshape(-1, 3).astype(np.int64)
        Ps.append(P)
        Is.append(I + base)
        base += len(P)
    return np.concatenate(Ps), np.concatenate(Is)


def write_parts(model, out_dir, base, mode, build, log, flat=False, close=True):
    """mode 'object': one STL per Rhino object; 'layer': one STL per layer.
    flat: lay each part flat (biggest face down, turned to need the fewest pieces) first.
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
    log('  Saving %d parts, one STL file each%s...' % (len(parts), ', laid flat' if flat else ''))
    MM = {'name': 'millimeter', 'meters': 0.001, 'value': 2}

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
        P, I = _part_mesh(gs, to_mm)
        if flat and len(I):
            P = lay_flat(P, I, build or (250, 250, 250))
        size = P.max(0) - P.min(0) if len(P) else np.zeros(3)
        one = [_Group(layer, np.ascontiguousarray(P).ravel(), I.astype(np.uint32), part=key)]
        if build is None or _fits(size, build):
            tris = _write_stl(one, 1.0, os.path.join(folder, name + '.stl'), 'Rhino File Convertor part ' + name)
            rows.append((name + '.stl', layer, size, 'fits the printer' if build else '', tris))
        else:
            pieces = cut({'groups': one, 'unit': MM, 'lines': []}, folder, name, build, lambda m: None, close=close,
                         flat=flat)
            if pieces:
                n_cut += 1
                rows.append((name + '_3dprint\\', layer, size, 'too big: cut into %d pieces' % len(pieces), sum(p[2] for p in pieces)))
            else:
                n_fail += 1
                rows.append((name, layer, size, 'NOT SAVED: far too big to cut (scale it down or check for stray geometry)', 0))
        if (i + 1) % 200 == 0:
            log('  parts saved: %d / %d' % (i + 1, len(parts)))

    with open(os.path.join(folder, 'parts.txt'), 'w', encoding='utf-8') as fh:
        fh.write('%s: one file per %s, actual size, millimetres%s\n' % (base, 'Rhino object' if mode == 'object' else 'layer',
                 ' (each part laid flat; sizes are as laid on the bed)' if flat else ''))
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


# ---------------------------------------------------------------- thicken paper-thin surfaces
def _unique_rows(q):
    """np.unique(q, axis=0, return_index=True, return_inverse=True) for an (n,3) int64 array,
    much faster: the three numbers are packed into one when they fit."""
    if not len(q):
        return q, np.zeros(0, np.int64), np.zeros(0, np.int64)
    mn = q.min(0)
    r = q - mn
    if int(r.max()) < (1 << 21):
        key = (r[:, 0] << 42) | (r[:, 1] << 21) | r[:, 2]
        _, first, inv = np.unique(key, return_index=True, return_inverse=True)
        return q[first], first, inv.reshape(-1)
    u, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    return u, first, inv.reshape(-1)


def _weld(P, I, tol):
    """Merge vertices closer than tol (model units) so faces that share an edge connect."""
    q = np.round(P / tol).astype(np.int64)
    uq, first, inv = _unique_rows(q)
    I = inv[I]
    keep = (I[:, 0] != I[:, 1]) & (I[:, 1] != I[:, 2]) & (I[:, 0] != I[:, 2])  # drop collapsed triangles
    return P[first], I[keep]


def thicken_mesh(P, I, t, tol):
    """P (n,3) float, I (m,3) int. Every connected piece that is not closed gets thickness t:
    the surface is offset t/2 to each side along its normals and the open edges get side walls.
    Closed pieces (already solid) are returned unchanged. Returns (P, I, n_thickened_pieces)."""
    P, I = _weld(P, I, tol)
    n = len(P)
    if not len(I):
        return P, I, 0
    # directed edges; an edge used by only one triangle is an open (boundary) edge
    a = I.reshape(-1)
    b = I[:, [1, 2, 0]].reshape(-1)
    key = np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b)
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    open_e = cnt[inv] == 1
    if not open_e.any():
        return P, I, 0
    lab = _components(I, n)
    open_labels = np.unique(lab[a[open_e]])
    tri_open = np.isin(lab[I[:, 0]], open_labels)

    # vertex normals weighted by each triangle's corner angle (so a side made of more triangles
    # does not pull harder), plus a mitre factor so the thickness holds at folds
    fn = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]])
    ufn = fn / np.maximum(np.linalg.norm(fn, axis=1), 1e-30)[:, None]
    vn = np.zeros_like(P)
    for k in range(3):
        e1 = P[I[:, (k + 1) % 3]] - P[I[:, k]]
        e2 = P[I[:, (k + 2) % 3]] - P[I[:, k]]
        cosang = np.einsum('ij,ij->i', e1, e2) / np.maximum(np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1), 1e-30)
        np.add.at(vn, I[:, k], ufn * np.arccos(np.clip(cosang, -1, 1))[:, None])
    ln = np.linalg.norm(vn, axis=1)
    weak = ln < 1e-20
    if weak.any():  # normals cancelled out (flipped faces): fall back to one adjacent face's normal
        fallback = np.zeros_like(P)
        for k in range(3):
            fallback[I[:, k]] = ufn
        vn[weak] = fallback[weak]
        ln[weak] = 1.0
    vn = vn / ln[:, None]
    mind = np.ones(n)
    for k in range(3):
        np.minimum.at(mind, I[:, k], np.einsum('ij,ij->i', ufn, vn[I[:, k]]))
    off = vn * (t / 2 / np.clip(mind, 0.5, 1.0))[:, None]

    top, bot = P + off, P - off
    Io = I[tri_open]
    parts = [I[~tri_open],            # closed pieces, untouched (indices into P)
             Io + n,                  # top skin
             Io[:, ::-1] + 2 * n]     # bottom skin, flipped to face outward
    ea, eb = a[open_e], b[open_e]     # boundary edges, in their triangle's direction
    parts.append(np.stack([ea + n, ea + 2 * n, eb + 2 * n], axis=1))
    parts.append(np.stack([ea + n, eb + 2 * n, eb + n], axis=1))
    allP = np.concatenate([P, top, bot])
    allI = np.concatenate(parts)
    used, newI = np.unique(allI, return_inverse=True)
    return allP[used], newI.reshape(-1, 3).astype(np.uint32), len(open_labels)


def _rot_to(d, target=np.array([0.0, 0.0, -1.0])):
    """Rotation matrix turning unit vector d onto target."""
    d = d / np.linalg.norm(d)
    v = np.cross(d, target)
    c = float(np.dot(d, target))
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1 / (1 + c))


def _rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def lay_flat(P, I, build):
    """Turn a part (P in mm) so its biggest flat face is on the bed, then spin it on the bed,
    picking the orientation that needs the fewest printer-sized pieces (then the lowest height).
    Returns P rotated and moved so it sits at the origin on z = 0."""
    fn = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]])
    area = np.linalg.norm(fn, axis=1)
    ok = area > 1e-12
    un, area = fn[ok] / area[ok, None], area[ok]
    # candidate "down" directions: the largest groups of faces pointing the same way
    keys, _, inv = _unique_rows(np.round(un * 100).astype(np.int64))
    keys = keys / 100.0
    tot = np.bincount(inv.reshape(-1), weights=area)
    cands = [keys[i] for i in np.argsort(tot)[::-1][:6]]
    # plus the part's thinnest direction (principal axes of its corners)
    V = P[np.unique(I)]
    if len(V) > 20000:
        V = V[np.random.default_rng(0).choice(len(V), 20000, replace=False)]
    if len(V) >= 3:
        w, vecs = np.linalg.eigh(np.cov((V - V.mean(0)).T))
        cands.append(vecs[:, 0])
    b = np.array(build, dtype=float)
    # how much flat surface each choice puts on the bed: the biggest flat side wins; only
    # choices nearly as flat are then compared on piece count (a wall must lie down, not
    # stand on its edge just because that fits in fewer pieces)
    flat = []
    for d in cands:
        nd = np.linalg.norm(d)
        flat.append(float(area[(un @ (np.asarray(d, float) / nd)) > 0.985].sum()) if nd > 1e-9 else 0.0)
    total = float(area.sum())
    top = max(flat) if flat else 0.0
    if top >= 0.05 * total:  # has real flat sides
        cands = [d for d, f in zip(cands, flat) if f >= 0.8 * top]
    best = None
    for d in cands:
        if np.linalg.norm(d) < 1e-9:
            continue
        R1 = _rot_to(np.asarray(d, float))
        Q = V @ R1.T
        for deg in range(0, 180, 3):
            R = _rot_z(math.radians(deg)) @ R1
            Qr = Q @ _rot_z(math.radians(deg)).T
            ext = Qr.max(0) - Qr.min(0)
            pieces = int(np.prod(np.ceil(ext / b - 1e-9).clip(1)))
            score = (pieces, round(ext[2], 3), round(ext[0] * ext[1], 1))
            if best is None or score < best[0]:
                best = (score, R)
    R = best[1] if best else np.eye(3)
    Q = P @ R.T
    return Q - Q.min(0)


# ---------------------------------------------------------------- make solid: close holes, else thicken
def _orient_consistent(I):
    """Flip triangles so neighbours agree on direction (each shared edge is used once each way).
    I: (m,3) int array of one connected piece. Returns a new array."""
    I = [tuple(r) for r in np.asarray(I).tolist()]
    m = len(I)
    edge_tris = {}
    for t in range(m):
        a, b, c = I[t]
        for u, v in ((a, b), (b, c), (c, a)):
            edge_tris.setdefault((min(u, v), max(u, v)), []).append(t)
    seen = np.zeros(m, bool)
    for start in range(m):
        if seen[start]:
            continue
        seen[start] = True
        stack = [start]
        while stack:
            t = stack.pop()
            a, b, c = I[t]
            for u, v in ((a, b), (b, c), (c, a)):
                for o in edge_tris[(min(u, v), max(u, v))]:
                    if seen[o]:
                        continue
                    x, y, z = I[o]
                    same_dir = (x, y) == (u, v) or (y, z) == (u, v) or (z, x) == (u, v)
                    if same_dir:  # neighbour runs the shared edge the same way: flip it
                        I[o] = (x, z, y)
                    seen[o] = True
                    stack.append(o)
    return np.array(I, dtype=np.int64).reshape(-1, 3)


def _boundary_loops(I):
    """Chain open edges (used by one triangle) into closed loops, following the triangles' direction."""
    a = I.reshape(-1)
    b = I[:, [1, 2, 0]].reshape(-1)
    n = int(I.max()) + 1
    key = np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b)
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    op = cnt[inv] == 1
    nxt = {}
    for u, v in zip(a[op].tolist(), b[op].tolist()):
        nxt.setdefault(u, []).append(v)
    loops = []
    while nxt:
        start = next(iter(nxt))
        loop, u = [start], start
        while True:
            vs = nxt.get(u)
            if not vs:
                return None  # boundary does not close up: not a simple hole
            v = vs.pop()
            if not vs:
                del nxt[u]
            if v == start:
                break
            loop.append(v)
            u = v
            if len(loop) > len(a):
                return None
        loops.append(loop)
    return loops


def _earclip(pts2):
    """Triangulate a simple polygon (k,2) given in order. Returns index triples in the same winding, or None."""
    k = len(pts2)
    idx = list(range(k))
    area = 0.5 * np.sum(pts2[:, 0] * np.roll(pts2[:, 1], -1) - np.roll(pts2[:, 0], -1) * pts2[:, 1])
    sgn = 1.0 if area >= 0 else -1.0
    out, guard = [], 0

    def cross(o, p, q):
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])

    while len(idx) > 3 and guard < 4 * k * k:
        guard += 1
        found = False
        for j in range(len(idx)):
            i0, i1, i2 = idx[j - 1], idx[j], idx[(j + 1) % len(idx)]
            A, B, C = pts2[i0], pts2[i1], pts2[i2]
            if cross(A, B, C) * sgn <= 1e-12:
                continue  # reflex corner, not an ear
            inside = False
            for q in idx:
                if q in (i0, i1, i2):
                    continue
                Pq = pts2[q]
                if (cross(A, B, Pq) * sgn >= 0 and cross(B, C, Pq) * sgn >= 0 and cross(C, A, Pq) * sgn >= 0):
                    inside = True
                    break
            if inside:
                continue
            out.append((i0, i1, i2))
            del idx[j]
            found = True
            break
        if not found:
            return None
    if len(idx) == 3:
        out.append(tuple(idx))
    return out


def _cap(P, loop):
    """Triangles closing one hole. The loop runs the way the surrounding triangles go, so the cap
    runs the other way. Returns (new_points, triangles using negative ids for new points)."""
    L = loop[::-1]
    pts = P[L]
    if len(L) <= 400:
        c = pts.mean(0)
        _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
        p2 = (pts - c) @ vt[:2].T
        tris = _earclip(p2)
        if tris is not None:
            return np.zeros((0, 3)), [(L[a], L[b], L[c]) for a, b, c in tris]
    # big or twisted hole: fan from its centre
    return pts.mean(0)[None, :], [(L[i], L[(i + 1) % len(L)], -1) for i in range(len(L))]


def _volume(P, I):
    T = P[I]
    return np.einsum('ij,ij->i', T[:, 0], np.cross(T[:, 1], T[:, 2])).sum() / 6


def _area(P, I):
    return 0.5 * np.linalg.norm(np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]]), axis=1).sum()


def _loop_info(P, loop):
    L = P[loop]
    seg = np.linalg.norm(np.roll(L, -1, 0) - L, axis=1)
    per = float(seg.sum())
    c = (L * (seg + np.roll(seg, 1))[:, None]).sum(0) / max(2 * per, 1e-30)  # centre along the outline
    nrm = np.cross(L, np.roll(L, -1, 0)).sum(0)  # loop area direction (Newell)
    na = np.linalg.norm(nrm)
    return L, seg, per, c, (nrm / na if na > 0 else nrm), na / 2


def _loft(P, A, B):
    """Triangles joining loop A to loop B (index lists, B already lined up with A's start and
    direction): a strip around the outline, walking both by distance along them."""
    def params(loop):
        L = P[loop]
        seg = np.linalg.norm(np.roll(L, -1, 0) - L, axis=1)
        u = np.concatenate([[0], np.cumsum(seg)])
        return u / max(u[-1], 1e-30)
    ua, ub = params(A), params(B)
    na, nb = len(A), len(B)
    i = j = 0
    tris = []
    while i < na or j < nb:
        if j >= nb or (i < na and ua[i + 1] <= ub[j + 1]):
            tris.append((A[i % na], A[(i + 1) % na], B[j % nb]))
            i += 1
        else:
            tris.append((A[i % na], B[(j + 1) % nb], B[j % nb]))
            j += 1
    return np.array(tris, dtype=np.int64)


def _join_sheet_pairs(P, sheets, t):
    """Find sheets that are the two skins of one thick object (same outline, facing each other,
    a gap smaller than the outline) and join them into one closed solid. Returns the joined
    triangle arrays; _join_sheet_pairs.used holds the sheet numbers that were used."""
    _join_sheet_pairs.used = set()
    info = []
    for k, (C, loops) in enumerate(sheets):
        if loops and len(loops) == 1 and len(loops[0]) >= 3:
            L, seg, per, c, nrm, area = _loop_info(P, loops[0])
            info.append((k, loops[0], L, per, c, nrm, area))
    out = []
    if len(info) < 2:
        return out
    cand = []
    for x in range(len(info)):
        for y in range(x + 1, len(info)):
            ka, la, La, pa, ca, na, aa = info[x]
            kb, lb, Lb, pb, cb, nb, ab = info[y]
            if abs(pa - pb) > 0.15 * max(pa, pb) or abs(float(na @ nb)) < 0.9:
                continue
            gap = float(np.linalg.norm(cb - ca))
            size = np.sqrt(max(aa, ab))
            if gap <= t * 0.5 or gap > 0.6 * size:
                continue
            cand.append((gap, x, y))
    cand.sort()
    taken = set()
    for gap, x, y in cand:
        if x in taken or y in taken:
            continue
        ka, la, La, pa, ca, _, _ = info[x]
        kb, lb, Lb, pb, cb, _, _ = info[y]
        # line B up with A: same start corner (after removing the gap), same direction
        best = None
        for lbb in (lb, lb[::-1]):
            Lbb = P[lbb]
            j0 = int(np.argmin(np.linalg.norm((Lbb - cb) - (La[0] - ca), axis=1)))
            B = list(lbb[j0:]) + list(lbb[:j0])
            # compare the two outlines at matching distances along them
            def sample(L, m=48):
                seg = np.linalg.norm(np.roll(L, -1, 0) - L, axis=1)
                u = np.concatenate([[0], np.cumsum(seg)])
                q = np.linspace(0, u[-1], m, endpoint=False)
                idx = np.clip(np.searchsorted(u, q, 'right') - 1, 0, len(L) - 1)
                f = ((q - u[idx]) / np.maximum(seg[idx], 1e-30))[:, None]
                return L[idx] + (np.roll(L, -1, 0)[idx] - L[idx]) * f
            err = float(np.mean(np.linalg.norm((sample(La) - ca) - (sample(P[B]) - cb), axis=1)))
            if best is None or err < best[0]:
                best = (err, B)
        if best[0] > 0.1 * max(pa, pb) / 4:
            continue
        side = _loft(P, list(la), best[1])
        C = np.concatenate([sheets[ka][0], sheets[kb][0], side])
        a = C.reshape(-1)
        b = C[:, [1, 2, 0]].reshape(-1)
        nn = len(P)
        _, cnt = np.unique(np.minimum(a, b) * nn + np.maximum(a, b), return_counts=True)
        if not np.all(cnt == 2):
            continue
        if len(C) <= 300000:
            C = _orient_consistent(C)
        vol = _volume(P, C)
        if abs(vol) < 1e-12:
            continue
        if vol < 0:
            C = C[:, ::-1]
        out.append(C)
        taken.update((x, y))
        _join_sheet_pairs.used.update((ka, kb))
    return out


def solidify_mesh(P, I, t, tol):
    """Make every connected piece a closed solid:
      - already closed: kept, turned outward if it was inside-out;
      - almost closed (missing faces, open seams): holes are filled;
      - a single sheet (filling would give no real volume): given thickness t.
    Returns (P, I, counts)."""
    P, I = _weld(P, I, tol)
    counts = {'closed': 0, 'filled': 0, 'thickened': 0}
    if not len(I):
        return P, I, counts
    lab = _components(I, len(P))
    tlab = lab[I[:, 0]]
    order = np.argsort(tlab, kind='stable')
    cuts = np.flatnonzero(np.diff(tlab[order])) + 1
    newP, newI, base = [P], [], len(P)
    sheets = []
    for blk in np.split(order, cuts):
        C = I[blk].astype(np.int64)
        loops = None
        a = C.reshape(-1)
        b = C[:, [1, 2, 0]].reshape(-1)
        nn = len(P)
        key = np.minimum(a, b) * nn + np.maximum(a, b)
        _, cnt = np.unique(key, return_counts=True)
        if np.all(cnt == 2):  # closed already
            d = a * nn + b
            if len(np.unique(d)) != len(d) and len(C) <= 300000:  # some faces flipped: make them agree
                C = _orient_consistent(C)
            if _volume(P, C) < 0:
                C = C[:, ::-1]
            counts['closed'] += 1
            newI.append(C)
            continue
        if np.all(cnt <= 2):  # a clean surface with holes: try to fill them
            C2 = _orient_consistent(C) if len(C) <= 300000 else C
            loops = _boundary_loops(C2)
            C = C2
        if loops:
            caps, extra = [], []
            for loop in loops:
                pts, tris = _cap(P, loop)
                if len(pts):
                    extra.append(pts[0])
                    nid = base + len(extra) - 1
                    tris = [tuple(nid if v == -1 else v for v in tr) for tr in tris]
                caps.extend(tris)
            allP = np.concatenate(newP + ([np.array(extra)] if extra else []))  # caps index past earlier fills
            capI = np.array(caps, dtype=np.int64).reshape(-1, 3)
            area0, area_cap = _area(P, C2), _area(allP, capI)
            closed = np.concatenate([C2, capI])
            vol = _volume(allP, closed)
            # a real hole is small next to the object; a sheet needs a lid as big as itself
            if area_cap <= 0.5 * area0 and abs(vol) > area0 * t * 0.25:
                if vol < 0:
                    closed = closed[:, ::-1]
                if extra:
                    newP.append(np.array(extra))
                    base += len(extra)
                newI.append(closed)
                counts['filled'] += 1
                continue
        # a sheet (or a surface too tangled to fill): first see if it faces a partner sheet
        sheets.append((C, loops))
    # front and back skins of one wall (no side faces): join their edges and fill between them
    joined = _join_sheet_pairs(P, sheets, t)
    for C in joined:
        newI.append(C)
        counts['filled'] += 1
    for k, (C, _) in enumerate(sheets):
        if k in _join_sheet_pairs.used:
            continue
        used, local = np.unique(C, return_inverse=True)
        tp, ti, _ = thicken_mesh(P[used], local.reshape(-1, 3), t, tol)
        newP.append(tp)
        newI.append(ti.astype(np.int64) + base)
        base += len(tp)
        counts['thickened'] += 1
    allP = np.concatenate(newP)
    allI = np.concatenate(newI) if newI else np.zeros((0, 3), np.int64)
    used, inv = np.unique(allI, return_inverse=True)
    return allP[used], inv.reshape(-1, 3).astype(np.uint32), counts


def make_solid(model, t_mm, log):
    """Close and fill every part so it prints as a solid (see solidify_mesh)."""
    to_mm = model['unit']['meters'] / 0.001
    t = t_mm / to_mm
    tol = 0.001 / to_mm  # weld vertices closer than 0.001 mm
    merged = {}
    for g in model['groups']:
        merged.setdefault((g.part, g.layer), []).append(g)
    out, tot = [], {'closed': 0, 'filled': 0, 'thickened': 0}
    for n, ((part, layer), gs) in enumerate(merged.items(), 1):
        Ps, Is, base = [], [], 0
        for g in gs:
            P = np.asarray(g.pos, dtype=np.float64).reshape(-1, 3)
            I = np.asarray(g.idx).reshape(-1, 3).astype(np.int64)
            Ps.append(P)
            Is.append(I + base)
            base += len(P)
        P, I, c = solidify_mesh(np.concatenate(Ps), np.concatenate(Is), t, tol)
        for k in tot:
            tot[k] += c[k]
        if len(I):
            out.append(_Group(layer, np.ascontiguousarray(P).ravel(), np.ascontiguousarray(I), part=part))
        if n % 200 == 0:
            log('  making solid: %d / %d parts' % (n, len(merged)))
    model['groups'] = out
    log('  Solid check: %d already closed, %d had holes that were filled, %d single surfaces were given %g mm thickness.'
        % (tot['closed'], tot['filled'], tot['thickened'], t_mm))
    return model


# ---------------------------------------------------------------- close the open faces left by a cut
def _earclip_fast(p2, eps=1e-12):
    """Ear clipping for a simple polygon that may touch itself at bridge points (duplicate
    coordinates). p2: (k,2). Returns index triples in the polygon's winding, or None.
    Corners on a straight run (common on flat cut faces) are left out while clipping and put
    back afterwards, which keeps big outlines fast."""
    k = len(p2)
    if k < 8:
        return _earclip_slow(p2, eps)
    prv, nxt = np.roll(p2, 1, 0), np.roll(p2, -1, 0)
    u, w = p2 - prv, nxt - p2
    cr = u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]
    dot = np.einsum('ij,ij->i', u, w)
    straight = (np.abs(cr) <= 1e-9 * np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1)) & (dot > 0)
    if straight.sum() < 4 or straight.all():
        return _earclip_slow(p2, eps)
    K = np.flatnonzero(~straight)
    t = _earclip_slow(p2[K], eps)
    if not t:
        return t
    out = set()
    edge = {}

    def add(tri):
        out.add(tri)
        x, y, z = tri
        edge[(x, y)] = edge[(y, z)] = edge[(z, x)] = tri

    for a, b, c in t:
        add((int(K[a]), int(K[b]), int(K[c])))
    for i in range(len(K)):
        a, b = int(K[i]), int(K[(i + 1) % len(K)])
        mids = list(range(a + 1, b)) if b > a else list(range(a + 1, k)) + list(range(0, b))
        if not mids:
            continue
        tri = edge.get((a, b))
        if tri is None or tri not in out:
            return _earclip_slow(p2, eps)
        out.discard(tri)
        j = tri.index(a)
        c = tri[(j + 2) % 3]
        chain = [a] + mids + [b]
        for x, y in zip(chain[:-1], chain[1:]):
            add((x, y, c))
    return list(out)


def _earclip_slow(p2, eps=1e-12):
    """Ear clipping for a simple polygon that may touch itself at bridge points (duplicate
    coordinates). p2: (k,2). Returns index triples in the polygon's winding, or None."""
    k = len(p2)
    if k < 3:
        return []
    area = 0.5 * float(np.sum(p2[:, 0] * np.roll(p2[:, 1], -1) - np.roll(p2[:, 0], -1) * p2[:, 1]))
    sgn = 1.0 if area >= 0 else -1.0
    pts = [tuple(p) for p in p2.tolist()]
    idx = list(range(k))

    def cross(o, a, b):
        return ((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])) * sgn

    def convex(j):
        n = len(idx)
        return cross(pts[idx[j - 1]], pts[idx[j]], pts[idx[(j + 1) % n]]) > eps

    out, j, misses = [], 0, 0
    while len(idx) > 3:
        n = len(idx)
        if misses > n:
            return None
        j %= n
        i0, i1, i2 = idx[j - 1], idx[j], idx[(j + 1) % n]
        A, B, C = pts[i0], pts[i1], pts[i2]
        ear = cross(A, B, C) > eps
        if ear:
            for q in idx:
                Q = pts[q]
                if q in (i0, i1, i2) or Q == A or Q == B or Q == C:
                    continue
                if cross(A, B, Q) >= -eps and cross(B, C, Q) >= -eps and cross(C, A, Q) >= -eps:
                    ear = False  # another corner sits inside (or on the edge of) this ear
                    break
        if ear:
            out.append((i0, i1, i2))
            del idx[j]
            misses = 0
        elif abs(cross(A, B, C)) <= eps:  # straight or zero-width corner: drop it without a triangle
            del idx[j]
            misses = 0
        else:
            j += 1
            misses += 1
    if len(idx) == 3 and abs(cross(pts[idx[0]], pts[idx[1]], pts[idx[2]])) > eps:
        out.append(tuple(idx))
    return out


def _seg_cross(p, q, a, b):
    def o(u, v, w):
        return (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])
    d1, d2, d3, d4 = o(a, b, p), o(a, b, q), o(p, q, a), o(p, q, b)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


def _bridge_holes(outer, holes, uv):
    """Join holes into the outer polygon with zero-width bridges so it can be ear-clipped.
    outer/holes: lists of point ids; uv: id -> (u, v)."""
    holes = sorted(holes, key=lambda h: -max(uv[i][0] for i in h))
    poly = list(outer)
    for hn, h in enumerate(holes):
        mi = max(range(len(h)), key=lambda i: uv[h[i]][0])
        M = uv[h[mi]]
        edges = [(poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly))]
        for h2 in holes[hn:]:
            edges += [(h2[i], h2[(i + 1) % len(h2)]) for i in range(len(h2))]
        cands = sorted(range(len(poly)), key=lambda i: (uv[poly[i]][0] < M[0], (uv[poly[i]][0] - M[0]) ** 2 + (uv[poly[i]][1] - M[1]) ** 2))
        pick = None
        for vi in cands:
            V = uv[poly[vi]]
            if all(not _seg_cross(M, V, uv[a], uv[b]) for a, b in edges
                   if a not in (poly[vi], h[mi]) and b not in (poly[vi], h[mi])):
                pick = vi
                break
        if pick is None:
            return None
        poly = poly[:pick + 1] + h[mi:] + h[:mi + 1] + poly[pick:]
    return poly


def _inside(pt, poly_uv):
    x, y = pt
    inside = False
    n = len(poly_uv)
    for i in range(n):
        x1, y1 = poly_uv[i]
        x2, y2 = poly_uv[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


# ---------------------------------------------------------------- fill the faces opened by a cut
def _section_loops(P, I, axis, value, tol=1e-6):
    """Slice a closed mesh with the plane coord[axis] == value. Returns (loops of 3D points, open chains)."""
    d = P[:, axis] - value
    D = d[I]
    below = D < 0
    nb = below.sum(1)
    X = (nb == 1) | (nb == 2)
    if not X.any():
        return [], 0
    It, Dt, Bt = I[X], D[X], below[X]
    pts = []
    for e0, e1 in ((0, 1), (1, 2), (2, 0)):
        cr = Bt[:, e0] != Bt[:, e1]
        a, b = P[It[:, e0]], P[It[:, e1]]
        t = (Dt[:, e0] / np.where(cr, Dt[:, e0] - Dt[:, e1], 1.0))[:, None]
        pts.append((np.where(cr[:, None], a + (b - a) * t, np.nan), cr))
    segs = []
    for k in range(len(It)):
        ends = [pts[e][0][k] for e in range(3) if pts[e][1][k]]
        if len(ends) == 2:
            segs.append(ends)
    if not segs:
        return [], 0
    S = np.array(segs)
    keys = np.round(S.reshape(-1, 3) / tol).astype(np.int64)
    uq, _, inv = _unique_rows(keys)
    inv = inv.reshape(-1, 2)
    coords = uq * tol
    adj = {}
    for a, b in inv.tolist():
        if a == b:
            continue
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    loops, broken, seen = [], 0, set()
    for start in list(adj):
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        ok = True
        while True:
            nbrs = [x for x in adj[cur] if x != prev]
            if len(adj[cur]) != 2 or not nbrs:
                ok = False
                break
            nxt = nbrs[0]
            if nxt == start:
                break
            if nxt in seen:
                ok = False
                break
            seen.add(nxt)
            loop.append(nxt)
            prev, cur = cur, nxt
        if ok and len(loop) >= 3:
            loops.append(coords[loop])
        else:
            broken += 1
    return loops, broken


def _fill_section(loops, axis):
    """Triangulate cross-section loops (outer outlines and their holes) lying on a plane
    perpendicular to axis. Returns (m,3,3) triangles facing +axis."""
    u, v = [k for k in range(3) if k != axis]
    pts, Ls, base = [], [], 0
    for L in loops:
        Ls.append(list(range(base, base + len(L))))
        pts.append(L)
        base += len(L)
    if not pts:
        return np.zeros((0, 3, 3))
    allp = np.concatenate(pts)
    uv = {i: (float(allp[i, u]), float(allp[i, v])) for i in range(len(allp))}

    def sarea(L):
        return 0.5 * sum(uv[L[i]][0] * uv[L[(i + 1) % len(L)]][1] - uv[L[(i + 1) % len(L)]][0] * uv[L[i]][1]
                         for i in range(len(L)))
    areas = [sarea(L) for L in Ls]
    # nesting depth decides outline vs hole (even depth = solid outline, odd = hole)
    depth = []
    for i, L in enumerate(Ls):
        pt = uv[L[0]]
        depth.append(sum(1 for j, M in enumerate(Ls) if j != i and abs(areas[j]) > abs(areas[i])
                         and _inside(pt, [uv[x] for x in M])))
    tris = []
    for i, L in enumerate(Ls):
        if depth[i] % 2:
            continue
        outer = L if areas[i] > 0 else L[::-1]  # counter-clockwise
        holes = []
        for j, M in enumerate(Ls):
            if depth[j] == depth[i] + 1 and _inside(uv[M[0]], [uv[x] for x in L]):
                holes.append(M if areas[j] < 0 else M[::-1])  # clockwise
        poly = _bridge_holes(outer, holes, uv) if holes else outer
        if poly is None:
            continue
        t = _earclip_fast(np.array([uv[x] for x in poly]))
        if t:
            tris += [(poly[a], poly[b], poly[c]) for a, b, c in t]
    if not tris:
        return np.zeros((0, 3, 3))
    T = allp[np.array(tris)]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    flip = n[:, axis] < 0
    T[flip] = T[flip][:, ::-1]
    return T


def _points_on_edges(BP, EP, EQ, tol):
    """For edges EP->EQ, find the points of BP lying on them (strictly between the ends).
    Returns (edge index, t along the edge) arrays. Uses sorted coordinates, so each edge only
    looks at points inside its own box."""
    D = EQ - EP
    L2 = np.einsum('ij,ij->i', D, D)
    lo_box, hi_box = np.minimum(EP, EQ) - 2 * tol, np.maximum(EP, EQ) + 2 * tol
    orders, los, cnts = [], [], []
    for ax in range(3):
        o = np.argsort(BP[:, ax], kind='stable')
        sx = BP[o, ax]
        lo = np.searchsorted(sx, lo_box[:, ax], 'left')
        hi = np.searchsorted(sx, hi_box[:, ax], 'right')
        orders.append(o)
        los.append(lo)
        cnts.append(hi - lo)
    cnts = np.stack(cnts, 1)
    best = np.argmin(cnts, 1)  # look along the axis with the fewest candidates
    cnt = cnts[np.arange(len(D)), best]
    cnt[L2 < tol * tol] = 0
    lo = np.stack(los, 1)[np.arange(len(D)), best]
    res_e, res_t, res_v = [], [], []
    ends = np.cumsum(cnt)
    starts = ends - cnt
    step = 5_000_000
    e0 = 0
    while e0 < len(D):
        e1 = int(np.searchsorted(ends, (starts[e0] if e0 < len(starts) else 0) + step, 'right'))
        e1 = max(e1, e0 + 1)
        c = cnt[e0:e1]
        tot = int(c.sum())
        if tot:
            eid = np.repeat(np.arange(e0, e1), c)
            off = np.arange(tot) - np.repeat(np.cumsum(c) - c, c)
            pos = lo[eid] + off
            ax = best[eid]
            vid = np.empty(tot, np.int64)
            for a in range(3):
                m = ax == a
                vid[m] = orders[a][pos[m]]
            d = D[eid]
            w = BP[vid] - EP[eid]
            t = np.einsum('ij,ij->i', w, d) / L2[eid]
            dist = np.linalg.norm(w - d * t[:, None], axis=1)
            ok = (t > 1e-6) & (t < 1 - 1e-6) & (dist < tol * 2)
            res_e.append(eid[ok])
            res_t.append(t[ok])
            res_v.append(vid[ok])
        e0 = e1
    if not res_e:
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0, np.int64)
    return np.concatenate(res_e), np.concatenate(res_t), np.concatenate(res_v)


def _weld_points(X, tol):
    """Group points closer than about tol (two offset grids, so near neighbours on either side of a
    grid line still meet). Returns (label per point, one representative coordinate per label)."""
    q1 = np.round(X / tol).astype(np.int64)
    q2 = np.round(X / tol + 0.5).astype(np.int64)
    _, _, c1 = _unique_rows(q1)
    _, _, c2 = _unique_rows(q2)
    lab = c1.copy()
    for _ in range(20):
        m2 = np.full(c2.max() + 1, np.iinfo(np.int64).max)
        np.minimum.at(m2, c2, lab)
        new = m2[c2]
        m1 = np.full(c1.max() + 1, np.iinfo(np.int64).max)
        np.minimum.at(m1, c1, new)
        new = m1[c1]
        if np.array_equal(new, lab):
            break
        lab = new
    uniq, first, inv = np.unique(lab, return_index=True, return_inverse=True)
    return inv.reshape(-1), X[first]


def fix_t_junctions(T, tol=1e-3):
    """Where one side of a seam has a long edge and the other side has several short ones along the
    same line, split the long edge's triangle so both sides share the same corners (closed mesh)."""
    for _ in range(4):
        inv, Vf = _weld_points(T.reshape(-1, 3), tol)
        V = Vf
        T = Vf[inv].reshape(-1, 3, 3)  # near-identical corners become exactly the same point
        I = inv.reshape(-1, 3)
        okt = (I[:, 0] != I[:, 1]) & (I[:, 1] != I[:, 2]) & (I[:, 0] != I[:, 2])
        if not okt.all():
            T, I = T[okt], I[okt]
        a = I.reshape(-1)
        b = I[:, [1, 2, 0]].reshape(-1)
        m = len(V)
        key = np.minimum(a, b).astype(np.int64) * m + np.maximum(a, b)
        _, inv2, cnt = np.unique(key, return_inverse=True, return_counts=True)
        op = np.flatnonzero(cnt[inv2.reshape(-1)] == 1)  # open edges (as triangle*3 + corner)
        if not len(op):
            return T
        bverts = np.unique(np.concatenate([a[op], b[op]]))
        BP = Vf[bverts]
        eidx, tval, pv = _points_on_edges(BP, Vf[a[op]], Vf[b[op]], tol)
        if not len(eidx):
            return T
        order = np.lexsort((tval, eidx))
        eidx, tval, pv = eidx[order], tval[order], pv[order]
        # one split edge per triangle per round (the loop repeats for the rest)
        e_glob = op[eidx]
        first_e = {}
        for e in e_glob[np.r_[True, e_glob[1:] != e_glob[:-1]]].tolist():
            first_e.setdefault(e // 3, e)
        chosen = np.array(sorted(first_e.values()))
        sel = np.isin(e_glob, chosen)
        e_sel, v_sel = e_glob[sel], pv[sel]
        brk = np.flatnonzero(np.diff(e_sel)) + 1
        out = []
        for es, vs in zip(np.split(e_sel, brk), np.split(v_sel, brk)):
            e = int(es[0])
            tri, corner = divmod(e, 3)
            A = T[tri][corner]
            B = T[tri][(corner + 1) % 3]
            C = T[tri][(corner + 2) % 3]
            chain = [A] + list(BP[vs]) + [B]
            for k in range(len(chain) - 1):
                out.append([chain[k], chain[k + 1], C])
        keep = np.ones(len(T), bool)
        keep[list(first_e.keys())] = False
        T = np.concatenate([T[keep], np.array(out)])
    return T


# ---------------------------------------------------------------- delete parts nobody will see
def _view_dirs():
    """Straight down, plus 8 views around at 20 degrees and 8 at 50 degrees above the horizon."""
    dirs = [np.array([0.0, 0.0, 1.0])]
    for elev in (20, 50):
        e = math.radians(elev)
        for k in range(8):
            a = math.radians(22.5 + 45 * k)
            dirs.append(np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)]))
    return dirs


def remove_hidden(model, log, px=20.0, step=10.0):
    """Delete whole parts (groups) that cannot be seen from above or from the sides (the finished
    model is never seen from below). Parts are sampled every `step` mm; a part is kept if any of its
    points is in front in any of the views (depth buffer with `px` mm pixels)."""
    to_mm = model['unit']['meters'] / 0.001
    groups = model['groups']
    if len(groups) < 2:
        return model
    pts, owner = [], []
    for gi, g in enumerate(groups):
        P = np.asarray(g.pos, dtype=np.float64).reshape(-1, 3) * to_mm
        I = np.asarray(g.idx, dtype=np.int64).reshape(-1, 3)
        if not len(I):
            continue
        T = P[I]
        # split faces (longest edge in half) until no edge is longer than `step`, then use the
        # centres of the small faces: an even spread with no holes, whatever the face shape
        S = [P]
        while len(T):
            e = np.stack([np.linalg.norm(T[:, 1] - T[:, 0], axis=1), np.linalg.norm(T[:, 2] - T[:, 1], axis=1),
                          np.linalg.norm(T[:, 0] - T[:, 2], axis=1)], 1)
            big = e.max(1) > step
            S.append(T[~big].mean(1))
            T, e = T[big], e[big]
            if not len(T):
                break
            k = e.argmax(1)  # longest edge k runs from corner k to corner k+1
            r = np.arange(len(T))
            A, B, C = T[r, k], T[r, (k + 1) % 3], T[r, (k + 2) % 3]
            M = (A + B) / 2
            T = np.concatenate([np.stack([A, M, C], 1), np.stack([M, B, C], 1)])
        S = np.concatenate(S)
        pts.append(S.astype(np.float32))
        owner.append(np.full(len(S), gi, np.int32))
    X = np.concatenate(pts)
    own = np.concatenate(owner)
    seen = np.zeros(len(groups), bool)
    tol = 1.5 * px
    for d in _view_dirs():
        # coordinates with d as "up"
        a = np.cross(d, [0.0, 0.0, 1.0]) if abs(d[2]) < 0.99 else np.array([1.0, 0.0, 0.0])
        a /= np.linalg.norm(a)
        b = np.cross(d, a)
        U, V, H = X @ a.astype(np.float32), X @ b.astype(np.float32), X @ d.astype(np.float32)
        iu = ((U - U.min()) / px).astype(np.int64)
        iv = ((V - V.min()) / px).astype(np.int64)
        cell = iu * (iv.max() + 1) + iv
        top = np.full(cell.max() + 1, -np.inf, np.float32)
        np.maximum.at(top, cell, H)
        vis = H >= top[cell] - tol
        seen[np.unique(own[vis])] = True
        if seen.all():
            break
    keep = [g for g, s in zip(groups, seen) if s]
    gone = len(groups) - len(keep)
    tri_gone = sum(np.asarray(g.idx).size // 3 for g, s in zip(groups, seen) if not s)
    model['groups'] = keep
    log('  Hidden parts: %d of %d parts cannot be seen from above or the sides and were left out '
        '(%d triangles).' % (gone, len(groups), tri_gone))
    return model
