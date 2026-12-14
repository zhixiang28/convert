#!/usr/bin/env python3
"""Rhino .3dm -> SketchUp-friendly DAE / OBJ / STL, run on your own computer.

Use this for files too big for the browser converter (index.html). The browser
reader has a hard 2 GB memory limit, so .3dm files over roughly 500 MB can fail
there. This script uses McNeel's native rhino3dm reader and is limited only by
your computer's RAM (about 2x the file size is typical).

Setup (once):
    pip install rhino3dm

Convert:
    python rhino_to_sketchup.py "My model.3dm"
    python rhino_to_sketchup.py "My model.3dm" --formats dae,obj,stl --units millimeter
    python rhino_to_sketchup.py *.3dm --hidden --curves

Output goes next to the .3dm file (or to --out). In SketchUp: File > Import,
choose COLLADA (*.dae). Each Rhino layer comes in as its own group.
"""
import argparse
import datetime
import glob
import math
import os
import re
import struct
import sys
import time
import uuid  # noqa: F401 - rhino3dm returns object ids as uuid.UUID; import it so app bundles include it
from array import array

try:
    import rhino3dm as rh
except ImportError:
    sys.exit("The Rhino reader is not installed. Run:  pip install rhino3dm")

UNIT_INFO = {  # UnitSystem value -> (name, metres)
    0: ('unitless', 1), 1: ('micron', 1e-6), 2: ('millimeter', 0.001), 3: ('centimeter', 0.01),
    4: ('meter', 1), 5: ('kilometer', 1000), 6: ('microinch', 2.54e-8), 7: ('mil', 2.54e-5),
    8: ('inch', 0.0254), 9: ('foot', 0.3048), 10: ('mile', 1609.344), 12: ('angstrom', 1e-10),
    13: ('nanometer', 1e-9), 14: ('decimeter', 0.1), 15: ('dekameter', 10), 16: ('hectometer', 100),
    17: ('megameter', 1e6), 18: ('gigameter', 1e9), 19: ('yard', 0.9144),
}
UNIT_BY_NAME = {v[0]: v for v in UNIT_INFO.values()}


_log_sink = None  # the window app sets this to show progress in its log box


def log(msg):
    if _log_sink:
        _log_sink(msg)
    elif sys.stdout is not None:  # a windowed .exe has no console
        print(msg, flush=True)


def rgb(c):
    """rhino3dm colours come back as (r, g, b, a) tuples."""
    if c is None:
        return None
    return (int(c[0]), int(c[1]), int(c[2]))


def hexc(c):
    return '#%02x%02x%02x' % c


def enum_val(e):
    return int(e) if not hasattr(e, 'value') else int(e.value)


# ---------------------------------------------------------------- read
class Group:
    __slots__ = ('layer', 'mat', 'pos', 'idx', 'part')

    def __init__(self, layer, mat, idx_type='I', part=None):
        self.layer, self.mat, self.part = layer, mat, part
        self.pos = array('d')
        self.idx = array(idx_type)

    @property
    def nverts(self):
        return len(self.pos) // 3


def open_doc(path):
    size = os.path.getsize(path)
    if size == 0:
        raise ValueError('The file is empty (0 bytes). If it lives in OneDrive/Dropbox/iCloud, make sure it is fully downloaded.')
    with open(path, 'rb') as fh:
        head = fh.read(32)
    if not head.startswith(b'3D Geometry File Format'):
        raise ValueError('This is not a Rhino .3dm file: it does not start with the Rhino header.')
    ver = head[24:32].decode('latin1').strip()
    doc = rh.File3dm.Read(path)
    if doc is None:
        raise ValueError('The Rhino reader could not open this file (Rhino file version %s). '
                         'It may be damaged or cut off; try opening it in Rhino and using Save As.' % ver)
    return doc, ver


def layer_names(doc):
    return [l.FullPath or l.Name or 'Layer %d' % i for i, l in enumerate(doc.Layers)]


def scan_layers(path):
    """List the file's layers for choosing parts: [(name, objects on it, visible)]."""
    doc, _ = open_doc(path)
    names = layer_names(doc)
    counts = [0] * len(names)
    for o in doc.Objects:
        a = o.Attributes
        if not a.IsInstanceDefinitionObject and 0 <= a.LayerIndex < len(names):
            counts[a.LayerIndex] += 1
    return [(n, counts[i], l.IsVisible) for i, (n, l) in enumerate(zip(names, doc.Layers))]


def read_model(path, hidden=False, curves=False, subd_level=2, curve_segs=32, only_layers=None, exact=False,
               by_object=False):
    """only_layers: set of layer full paths to convert (None = all layers). A parent
    includes its sub-layers unless exact (the window app lists every layer itself)."""
    t = time.time()
    doc, ver = open_doc(path)
    log('  read in %.1fs (Rhino file version %s)' % (time.time() - t, ver))

    unit_val = enum_val(doc.Settings.ModelUnitSystem)
    unit = UNIT_INFO.get(unit_val, ('unitless', 1))

    layers = []
    for i, l in enumerate(doc.Layers):
        layers.append({'name': l.FullPath or l.Name or 'Layer %d' % i, 'color': rgb(l.Color),
                       'visible': l.IsVisible, 'rmat': l.RenderMaterialIndex})
    hidden_paths = [l['name'] for l in layers if not l['visible']]
    for l in layers:
        l['hidden'] = any(l['name'] == p or l['name'].startswith(p + '::') for p in hidden_paths)
        # choosing a parent layer includes its sub-layers
        l['chosen'] = only_layers is None or l['name'] in only_layers or (
            not exact and any(l['name'].startswith(p + '::') for p in only_layers))
    if only_layers is not None:
        unknown = [p for p in only_layers if not any(l['name'] == p or l['name'].startswith(p + '::') for l in layers)]
        if unknown:
            log('  these chosen layers are not in this file: %s' % ', '.join(sorted(unknown)))

    mats = []
    for i, m in enumerate(doc.Materials):
        mats.append({'name': m.Name or 'Material %d' % i, 'color': rgb(m.DiffuseColor),
                     'alpha': 1 - (m.Transparency or 0)})

    objs = list(doc.Objects)
    by_id = {str(o.Attributes.ObjectId): o for o in objs}

    groups = {}       # (part, layer, mat) -> Group; part is the top-level object when by_object
    cur_part = [None]  # set per top-level object while it is meshed
    line_groups = {}  # layer -> Group (idx holds segment pairs)
    mat_table = {}    # key -> {name, color, alpha}
    stats = {'meshed': 0, 'curves': 0, 'skipped': {}, 'noMesh': 0, 'hiddenSkipped': 0, 'notChosen': 0,
             'blocks': 0, 'tris': 0, 'verts': 0}

    def skip(why):
        stats['skipped'][why] = stats['skipped'].get(why, 0) + 1

    MS, CS, OT = rh.ObjectMaterialSource, rh.ObjectColorSource, rh.ObjectType

    def pick_material(a, layer):
        ms = a.MaterialSource
        mi = -1
        if ms == MS.MaterialFromObject:
            mi = a.MaterialIndex
        elif layer:
            mi = layer['rmat']
        if 0 <= mi < len(mats):
            m = mats[mi]
            key = 'm%d' % mi
            mat_table.setdefault(key, {'name': m['name'], 'color': m['color'] or (200, 200, 200), 'alpha': m['alpha']})
            return key
        c = rgb(a.ObjectColor) if a.ColorSource == CS.ColorFromObject else (layer['color'] if layer else None)
        if not c or c == (0, 0, 0):
            c = (200, 200, 200)  # black reads badly as a SketchUp material
        key = 'c' + hexc(c)
        mat_table.setdefault(key, {'name': 'Colour ' + hexc(c)[1:].upper(), 'color': c, 'alpha': 1})
        return key

    def xform_pts(p, xf):
        if not xf:
            return p
        a, b, c, d, e, f, g, h, i, j, k, l = xf[:12]
        out = [0.0] * len(p)
        for n in range(0, len(p), 3):
            x, y, z = p[n], p[n + 1], p[n + 2]
            out[n] = a * x + b * y + c * z + d
            out[n + 1] = e * x + f * y + g * z + h
            out[n + 2] = i * x + j * y + k * z + l
        return out

    def add_mesh(mesh, xf, lname, mkey):
        if mesh is None:
            return False
        nv = mesh.Vertices.Count
        if nv < 3 or mesh.Faces.Count == 0:
            return False
        p = xform_pts(mesh.Vertices.ToFloatArray(), xf)
        q = mesh.Faces.ToIntArray(False)  # 4 per face; triangle when the last two match
        key = (cur_part[0], lname, mkey)
        g = groups.get(key)
        if g is None:
            g = groups[key] = Group(lname, mkey, part=cur_part[0])
        base = g.nverts
        g.pos.extend(p)
        tri = array('I')
        for n in range(0, len(q), 4):
            a, b, c, d = q[n] + base, q[n + 1] + base, q[n + 2] + base, q[n + 3] + base
            tri.extend((a, b, c))
            if q[n + 2] != q[n + 3]:
                tri.extend((c, d, a))
        g.idx.extend(tri)
        stats['tris'] += len(tri) // 3
        stats['verts'] += nv
        return True

    def add_curve(curve, xf, lname, mkey):
        pts = []
        if isinstance(curve, rh.LineCurve):
            pts = [curve.PointAtStart, curve.PointAtEnd]
        elif isinstance(curve, rh.PolylineCurve):
            pts = [curve.Point(i) for i in range(curve.PointCount)]
        else:
            d0, d1 = curve.Domain.T0, curve.Domain.T1
            n = curve_segs
            if getattr(curve, 'Degree', 3) == 1 and hasattr(curve, 'Points'):
                n = max(1, len(curve.Points) - 1)
            pts = [curve.PointAt(d0 + (d1 - d0) * i / n) for i in range(n + 1)]
        if len(pts) < 2:
            return False
        flat = []
        for pt in pts:
            flat.extend((pt.X, pt.Y, pt.Z))
        flat = xform_pts(flat, xf)
        g = line_groups.get(lname)
        if g is None:
            g = line_groups[lname] = Group(lname, mkey)
        base = g.nverts
        g.pos.extend(flat)
        for i in range(len(pts) - 1):
            g.idx.extend((base + i, base + i + 1))
        return True

    def mul(a, b):  # 4x4 row-major
        return [sum(a[i * 4 + j] * b[j * 4 + k] for j in range(4)) for i in range(4) for k in range(4)]

    def handle(obj, xf, depth, parent_layer):
        g, a = obj.Geometry, obj.Attributes
        li = a.LayerIndex
        layer = layers[li] if 0 <= li < len(layers) else parent_layer
        if depth == 0 and only_layers is not None:
            if not layer or not layer['chosen']:
                stats['notChosen'] += 1
                return
            if not hidden and not a.Visible:  # a chosen layer is used even if hidden; hidden objects still follow the option
                stats['hiddenSkipped'] += 1
                return
        elif not hidden and depth == 0 and (not a.Visible or (layer and layer['hidden'])):
            stats['hiddenSkipped'] += 1
            return
        lname = layer['name'] if layer else 'Default'
        T = g.ObjectType
        ok = False
        if T == OT.Mesh:
            ok = add_mesh(g, xf, lname, pick_material(a, layer))
        elif T == OT.Brep:
            mk = pick_material(a, layer)
            for i in range(len(g.Faces)):
                if add_mesh(g.Faces[i].GetMesh(rh.MeshType.Any), xf, lname, mk):
                    ok = True
            if not ok:
                stats['noMesh'] += 1
        elif T == OT.Extrusion:
            ok = add_mesh(g.GetMesh(rh.MeshType.Any), xf, lname, pick_material(a, layer))
            if not ok:
                stats['noMesh'] += 1
        elif T == OT.SubD:
            try:
                g.Subdivide(subd_level)
                ok = add_mesh(rh.Mesh.CreateFromSubDControlNet(g, False), xf, lname, pick_material(a, layer))
            except Exception:
                ok = False
            if not ok:
                stats['noMesh'] += 1
        elif T == OT.InstanceReference:
            idef = doc.InstanceDefinitions.FindId(g.ParentIdefId)
            if idef is not None and depth < 12:
                stats['blocks'] += 1
                m = list(g.Xform.ToFloatArray(True))
                nxf = mul(xf, m) if xf else m
                for oid in idef.GetObjectIds():
                    o = by_id.get(str(oid))
                    if o is not None:
                        handle(o, nxf, depth + 1, layer)
                return
            skip('Block (missing definition)')
            return
        elif T == OT.Curve:
            if curves:
                if add_curve(g, xf, lname, pick_material(a, layer)):
                    stats['curves'] += 1
                return
            skip('Curves')
            return
        else:
            names = {OT.PointSet: 'Point clouds', OT.Point: 'Points', OT.TextDot: 'Text dots', OT.Light: 'Lights',
                     OT.Annotation: 'Annotations', OT.Hatch: 'Hatches', OT.Detail: 'Details'}
            skip(names.get(T, 'Other objects'))
            return
        if ok:
            stats['meshed'] += 1

    n = len(objs)
    t = time.time()
    for i, o in enumerate(objs):
        if not o.Attributes.IsInstanceDefinitionObject:
            if by_object:  # (index, Rhino object name) identifies the part
                cur_part[0] = (i, o.Attributes.Name or '')
            handle(o, None, 0, None)
        if (i + 1) % 2000 == 0 and time.time() - t > 2:
            log('  meshing objects: %d / %d' % (i + 1, n))
            t = time.time()

    return {'unit': {'name': unit[0], 'meters': unit[1], 'value': unit_val},
            'groups': list(groups.values()), 'lines': list(line_groups.values()),
            'materials': mat_table, 'stats': stats, 'layerCount': len(layers)}


# ---------------------------------------------------------------- write
def fmt(v):
    r = round(v, 5)
    if r == 0:
        return '0'
    s = repr(r)
    return s[:-2] if s.endswith('.0') else s


def xml(s):
    return (str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
            .replace('"', '&quot;').replace("'", '&apos;'))


def safe_id(s, used):
    b = re.sub(r'[^A-Za-z0-9_\-]+', '_', str(s))
    b = re.sub(r'^([^A-Za-z_])', r'_\1', b) or 'id'
    i, n = b, 2
    while i in used:
        i = '%s_%d' % (b, n)
        n += 1
    used.add(i)
    return i


def write_nums(fh, arr, f, scale=None, offset=0):
    """Write a big number array in chunks so we never build one huge string."""
    step = 60000
    first = True
    for s in range(0, len(arr), step):
        chunk = arr[s:s + step]
        if scale is not None:
            txt = ' '.join(f(v * scale) for v in chunk)
        else:
            txt = ' '.join(str(v + offset) for v in chunk)
        if not first:
            fh.write(' ')
        fh.write(txt)
        first = False


def write_dae(model, scale, meta, path):
    used, mat_ids = set(), {}
    with open(path, 'w', encoding='utf-8', newline='\n') as fh:
        now = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
        u = meta['outUnit']
        fh.write('<?xml version="1.0" encoding="utf-8"?>\n'
                 '<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">\n'
                 '<asset><contributor><authoring_tool>Rhino File Convertor</authoring_tool><comments>%s</comments></contributor>'
                 '<created>%s</created><modified>%s</modified><unit name="%s" meter="%s"/><up_axis>Z_UP</up_axis></asset>\n'
                 % (xml(meta['source']), now, now, u['name'], u['meters']))
        effects, materials = [], []
        for key, m in model['materials'].items():
            mid = safe_id('mat_' + m['name'], used)
            mat_ids[key] = mid
            col = ' '.join('%.4f' % (v / 255) for v in m['color'])
            tr = ('<transparent opaque="A_ONE"><color>0 0 0 %.3f</color></transparent><transparency><float>1</float></transparency>'
                  % m['alpha']) if m['alpha'] < 1 else ''
            effects.append('<effect id="%s-fx"><profile_COMMON><technique sid="common"><lambert><diffuse><color>%s 1</color></diffuse>%s'
                           '</lambert></technique></profile_COMMON></effect>\n' % (mid, col, tr))
            materials.append('<material id="%s" name="%s"><instance_effect url="#%s-fx"/></material>\n' % (mid, xml(m['name']), mid))
        fh.write('<library_effects>\n%s</library_effects>\n' % ''.join(effects))
        fh.write('<library_materials>\n%s</library_materials>\n' % ''.join(materials))

        by_layer = {}
        for g in model['groups']:
            by_layer.setdefault(g.layer, ([], []))[0].append(g)
        for g in model['lines']:
            by_layer.setdefault(g.layer, ([], []))[1].append(g)

        fh.write('<library_geometries>\n')
        nodes = []
        for lname, (tris, lines) in by_layer.items():
            gid = safe_id('geo_' + lname, used)
            parts = tris + lines
            npos = sum(len(g.pos) for g in parts)
            fh.write('<geometry id="%s" name="%s"><mesh><source id="%s-p"><float_array id="%s-pa" count="%d">'
                     % (gid, xml(lname), gid, gid, npos))
            first = True
            for g in parts:
                if len(g.pos):
                    if not first:
                        fh.write(' ')
                    write_nums(fh, g.pos, fmt, scale)
                    first = False
            fh.write('</float_array><technique_common><accessor source="#%s-pa" count="%d" stride="3">'
                     '<param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>'
                     '</accessor></technique_common></source><vertices id="%s-v"><input semantic="POSITION" source="#%s-p"/></vertices>'
                     % (gid, npos // 3, gid, gid))
            base, binds = 0, []
            for g in tris:
                mid = mat_ids[g.mat]
                if mid not in binds:
                    binds.append(mid)
                fh.write('<triangles material="%s" count="%d"><input semantic="VERTEX" source="#%s-v" offset="0"/><p>'
                         % (mid, len(g.idx) // 3, gid))
                write_nums(fh, g.idx, None, offset=base)
                fh.write('</p></triangles>')
                base += g.nverts
            for g in lines:
                mid = mat_ids[g.mat]
                if mid not in binds:
                    binds.append(mid)
                fh.write('<lines material="%s" count="%d"><input semantic="VERTEX" source="#%s-v" offset="0"/><p>'
                         % (mid, len(g.idx) // 2, gid))
                write_nums(fh, g.idx, None, offset=base)
                fh.write('</p></lines>')
                base += g.nverts
            fh.write('</mesh></geometry>\n')
            bind = ''.join('<instance_material symbol="%s" target="#%s"/>' % (m, m) for m in binds)
            nodes.append('<node id="%s" name="%s"><instance_geometry url="#%s"><bind_material><technique_common>%s'
                         '</technique_common></bind_material></instance_geometry></node>\n'
                         % (safe_id('node_' + lname, used), xml(lname.replace('::', ' - ')), gid, bind))
        fh.write('</library_geometries>\n')
        fh.write('<library_visual_scenes><visual_scene id="scene" name="%s">\n%s</visual_scene></library_visual_scenes>\n'
                 '<scene><instance_visual_scene url="#scene"/></scene>\n</COLLADA>\n' % (xml(meta['name']), ''.join(nodes)))


def write_obj(model, scale, meta, obj_path, mtl_path):
    used, mname = set(), {}
    with open(mtl_path, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('# %s\n' % meta['name'])
        for key, m in model['materials'].items():
            n = safe_id(m['name'], used)
            mname[key] = n
            r, g, b = (v / 255 for v in m['color'])
            fh.write('newmtl %s\nKd %.4f %.4f %.4f\nd %.3f\nillum 1\n\n' % (n, r, g, b, m['alpha']))
    with open(obj_path, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('# %s - converted from Rhino, units: %s\nmtllib %s\n' % (meta['name'], meta['outUnit']['name'], os.path.basename(mtl_path)))
        off, last = 1, None
        for g in sorted(model['groups'], key=lambda g: g.layer):
            if g.layer != last:
                fh.write('g %s\n' % re.sub(r'\s+', '_', g.layer).replace('::', '-'))
                last = g.layer
            P = g.pos
            for s in range(0, len(P), 60000):
                c = P[s:s + 60000]
                fh.write(''.join('v %s %s %s\n' % (fmt(c[i] * scale), fmt(c[i + 1] * scale), fmt(c[i + 2] * scale))
                                 for i in range(0, len(c), 3)))
            fh.write('usemtl %s\n' % mname[g.mat])
            I = g.idx
            for s in range(0, len(I), 60000):
                c = I[s:s + 60000]
                fh.write(''.join('f %d %d %d\n' % (c[i] + off, c[i + 1] + off, c[i + 2] + off) for i in range(0, len(c), 3)))
            off += g.nverts


def write_3mf(model, scale, meta, path):
    """3MF (millimetres): one object made of parts, one part per Rhino object (or layer), each at
    its real position. A slicer opens it assembled; split it there into objects or parts."""
    import io
    import zipfile
    from xml.sax.saxutils import quoteattr
    parts = {}
    for g in model['groups']:
        if len(g.idx):
            parts.setdefault(g.part if g.part is not None else g.layer, []).append(g)
    keys = sorted(parts, key=lambda k: (parts[k][0].layer, str(k)))
    mats = list(model['materials'])
    mat_ix = {k: i for i, k in enumerate(mats)}
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.writestr('[Content_Types].xml',
                    '<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                    '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
        zf.writestr('_rels/.rels',
                    '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                    '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
                    'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        with zf.open('3D/3dmodel.model', 'w', force_zip64=True) as raw:
            fh = io.TextIOWrapper(raw, encoding='utf-8', newline='\n')
            fh.write('<?xml version="1.0" encoding="UTF-8"?>\n'
                     '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
                     '<metadata name="Title">%s</metadata>\n<metadata name="Application">Rhino File Convertor</metadata>\n'
                     '<resources>\n' % meta['name'].replace('&', '&amp;').replace('<', '&lt;'))
            if mats:
                fh.write('<basematerials id="1">\n')
                for k in mats:
                    m = model['materials'][k]
                    fh.write('<base name=%s displaycolor="#%02X%02X%02X%02X"/>\n' % (
                        quoteattr(m['name']), *m['color'], int(round(255 * m['alpha']))))
                fh.write('</basematerials>\n')
            ids = []
            for n, key in enumerate(keys):
                gs = parts[key]
                oid = n + 2
                ids.append(oid)
                if isinstance(key, tuple):
                    idx, oname = key
                    name = '%s %s' % (gs[0].layer.split('::')[-1], oname or idx + 1)
                else:
                    name = str(key).replace('::', ' - ')
                fh.write('<object id="%d" type="model" name=%s%s>\n<mesh>\n<vertices>\n' % (
                    oid, quoteattr(name), (' pid="1" pindex="%d"' % mat_ix[gs[0].mat]) if gs[0].mat in mat_ix else ''))
                for g in gs:
                    P = g.pos if not hasattr(g.pos, 'reshape') else g.pos.reshape(-1)
                    for s0 in range(0, len(P), 90000):
                        c = P[s0:s0 + 90000]
                        c = c.tolist()
                        fh.write(''.join('<vertex x="%.4f" y="%.4f" z="%.4f"/>\n' % (c[i] * scale, c[i + 1] * scale, c[i + 2] * scale)
                                         for i in range(0, len(c), 3)))
                fh.write('</vertices>\n<triangles>\n')
                off = 0
                for g in gs:
                    I = g.idx if not hasattr(g.idx, 'reshape') else g.idx.reshape(-1)
                    for s0 in range(0, len(I), 90000):
                        c = I[s0:s0 + 90000]
                        c = c.tolist()
                        fh.write(''.join('<triangle v1="%d" v2="%d" v3="%d"/>\n' % (c[i] + off, c[i + 1] + off, c[i + 2] + off)
                                         for i in range(0, len(c), 3)))
                    off += g.nverts
                fh.write('</triangles>\n</mesh>\n</object>\n')
            whole = len(keys) + 2
            fh.write('<object id="%d" type="model" name=%s>\n<components>\n' % (whole, quoteattr(meta['name'])))
            fh.write(''.join('<component objectid="%d"/>\n' % i for i in ids))
            fh.write('</components>\n</object>\n</resources>\n<build>\n<item objectid="%d"/>\n</build>\n</model>\n' % whole)
            fh.flush()
            fh.detach()


def write_stl(model, scale, path):
    n = sum(len(g.idx) // 3 for g in model['groups'])
    pack = struct.Struct('<12fH').pack
    with open(path, 'wb') as fh:
        fh.write(b'Converted from Rhino .3dm'.ljust(80, b'\0'))
        fh.write(struct.pack('<I', n))
        for g in model['groups']:
            P, I = g.pos, g.idx
            buf = []
            for t in range(0, len(I), 3):
                a, b, c = I[t] * 3, I[t + 1] * 3, I[t + 2] * 3
                ax, ay, az = P[a], P[a + 1], P[a + 2]
                bx, by, bz = P[b], P[b + 1], P[b + 2]
                cx, cy, cz = P[c], P[c + 1], P[c + 2]
                ux, uy, uz = bx - ax, by - ay, bz - az
                vx, vy, vz = cx - ax, cy - ay, cz - az
                nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
                l = math.sqrt(nx * nx + ny * ny + nz * nz) or 1
                buf.append(pack(nx / l, ny / l, nz / l, ax * scale, ay * scale, az * scale,
                                bx * scale, by * scale, bz * scale, cx * scale, cy * scale, cz * scale, 0))
                if len(buf) >= 50000:
                    fh.write(b''.join(buf))
                    buf = []
            fh.write(b''.join(buf))


# ---------------------------------------------------------------- main
def mb(path):
    return '%.1f MB' % (os.path.getsize(path) / 1048576)


def _load(path, args, by_object=False):
    only, exact = getattr(args, 'layers', None), False
    if isinstance(only, dict):  # the window app passes an exact choice per file
        only, exact = only.get(path), True
    model = read_model(path, hidden=args.hidden, curves=getattr(args, 'curves', False), subd_level=getattr(args, 'subd', 2),
                       only_layers=set(only) if only is not None else None, exact=exact, by_object=by_object)
    s = model['stats']
    log('  %d objects meshed, %d triangles, %d blocks, %d layers' % (s['meshed'], s['tris'], s['blocks'], model['layerCount']))
    if s['notChosen']:
        log('  %d objects on layers you did not choose were left out' % s['notChosen'])
    if s['hiddenSkipped']:
        log('  %d hidden objects skipped (tick "Include hidden" or use --hidden to include them)' % s['hiddenSkipped'])
    if s['noMesh']:
        log('  %d surfaces had no render mesh saved in the file and were left out.' % s['noMesh'])
        log('    Fix: open the file in Rhino, run Mesh or shade the viewport, then save normally (not "Save small").')
    for why, n in sorted(s['skipped'].items()):
        log('  skipped %d: %s' % (n, why))
    return model


def _out_dir(path, args):
    d = args.out or os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    return d


def _write_formats(model, fmts, scale, meta, out_dir, base):
    written = []
    if 'dae' in fmts:
        p = os.path.join(out_dir, base + '.dae')
        write_dae(model, scale, meta, p)
        written.append(p)
    if 'obj' in fmts:
        p, m = os.path.join(out_dir, base + '.obj'), os.path.join(out_dir, base + '.mtl')
        write_obj(model, scale, meta, p, m)
        written += [p, m]
    if 'stl' in fmts:
        p = os.path.join(out_dir, base + '.stl')
        write_stl(model, scale, p)
        written.append(p)
    if '3mf' in fmts:  # 3MF is always millimetres (what slicers expect)
        p = os.path.join(out_dir, base + '.3mf')
        write_3mf(model, model['unit']['meters'] / 0.001, meta, p)
        written.append(p)
    return written


def _convert_each(model, each, fmts, scale, meta, out_dir, base, out_u):
    """One output file (per format) for each Rhino layer, or each Rhino object."""
    import print_cut
    parts = {}
    for g in model['groups']:
        parts.setdefault(g.part if each == 'object' else g.layer, ([], []))[0].append(g)
    for g in model['lines']:
        parts.setdefault(getattr(g, 'part', None) if each == 'object' else g.layer, ([], []))[1].append(g)
    folder = os.path.join(out_dir, base + ('_objects' if each == 'object' else '_layers'))
    os.makedirs(folder, exist_ok=True)
    log('  Saving %d %s, one file each, to %s' % (len(parts), 'objects' if each == 'object' else 'layers', folder))
    used, n, total = set(), 0, 0
    for key in sorted(parts, key=lambda k: str(k)):
        gs, ls = parts[key]
        layer = (gs or ls)[0].layer
        if each == 'object' and isinstance(key, tuple):
            idx, oname = key
            leaf = layer.split('::')[-1]
            name = print_cut._safe('%s_%s' % (leaf, oname) if oname else '%s_%d' % (leaf, idx + 1), used)
        else:
            name = print_cut._safe(layer.replace('::', ' - '), used)
        sub = dict(model, groups=gs, lines=ls)
        written = _write_formats(sub, fmts, scale, dict(meta, name=name), folder, name)
        n += 1
        total += sum(os.path.getsize(p) for p in written)
        if n % 100 == 0:
            log('  saved %d / %d' % (n, len(parts)))
    log('  wrote %d files per format (%s in all)' % (n, '%.1f MB' % (total / 1e6)))
    log('  units: %s' % out_u['name'])
    return n > 0


def convert(path, args):
    """Step 1: .3dm -> DAE / OBJ / STL."""
    log('Converting %s (%s)' % (path, mb(path)))
    each = getattr(args, 'each', None)
    fmts = [f.strip().lower() for f in args.formats.split(',') if f.strip()]
    # 3MF keeps each Rhino object as its own part, so it can be split in the slicer
    model = _load(path, args, by_object=(each == 'object' or '3mf' in fmts))
    if not model['groups'] and not model['lines']:
        log('  No 3D geometry was found to convert.')
        return False
    if args.units == 'auto':
        out_u = {'name': model['unit']['name'], 'meters': model['unit']['meters']}
    else:
        name, meters = UNIT_BY_NAME[args.units]
        out_u = {'name': name, 'meters': meters}
    base = os.path.splitext(os.path.basename(path))[0]
    out_dir = _out_dir(path, args)
    meta = {'name': base, 'source': os.path.basename(path), 'outUnit': out_u}
    scale = model['unit']['meters'] / out_u['meters']

    import print_cut  # numpy is only needed from here on
    print_cut.report(model, log, (250, 250, 250), grid=False)

    if each:
        return _convert_each(model, each, fmts, scale, meta, out_dir, base, out_u)
    written = _write_formats(model, fmts, scale, meta, out_dir, base)
    for p in written:
        log('  wrote %s (%s)' % (p, mb(p)))
    if written:
        log('  units: %s' % out_u['name'])
    return bool(written)


def _print_3mf(model, out_dir, base, split, flat, build):
    """One 3MF per part (split 'object' or 'layer'; None: the whole model in one 3MF), not cut.
    Each Rhino object is its own part inside the 3MF. flat: lay each file's contents flat."""
    import numpy as np
    import print_cut
    to_mm = model['unit']['meters'] / 0.001
    files = {}
    for g in model['groups']:
        key = g.part if split == 'object' else (g.layer if split == 'layer' else base)
        files.setdefault(key, []).append(g)
    folder = os.path.join(out_dir, base + '_3mf')
    os.makedirs(folder, exist_ok=True)
    log('  Saving %d 3MF file%s (not cut; split or cut them in the slicer)%s...'
        % (len(files), '' if len(files) == 1 else 's', ', laid flat' if flat else ''))
    used, big = set(), 0
    for key in sorted(files, key=str):
        gs = files[key]
        Ps = [np.asarray(g.pos, dtype=np.float64).reshape(-1, 3) * to_mm for g in gs]
        Is = [np.asarray(g.idx, dtype=np.int64).reshape(-1, 3) for g in gs]
        if flat:
            offs = np.cumsum([0] + [len(P) for P in Ps])
            allP = print_cut.lay_flat(np.concatenate(Ps), np.concatenate([I + o for I, o in zip(Is, offs)]), build)
            Ps = [allP[offs[k]:offs[k + 1]] for k in range(len(Ps))]
        out = []
        for g, P, I in zip(gs, Ps, Is):
            ng = print_cut._Group(g.layer, P.reshape(-1), I.astype(np.uint32), part=g.part)
            ng.mat = g.mat
            out.append(ng)
        allP = np.concatenate(Ps)
        if not print_cut._fits(allP.max(0) - allP.min(0), build):
            big += 1
        if split == 'object' and isinstance(key, tuple):
            idx, oname = key
            leaf = gs[0].layer.split('::')[-1]
            name = print_cut._safe('%s_%s' % (leaf, oname) if oname else '%s_%d' % (leaf, idx + 1), used)
        elif split == 'layer':
            name = print_cut._safe(gs[0].layer.replace('::', ' - '), used)
        else:
            name = print_cut._safe(base, used)
        sub = dict(model, groups=out, lines=[])
        write_3mf(sub, 1.0, {'name': name}, os.path.join(folder, name + '.3mf'))
    log('  %d 3MF file%s saved to %s' % (len(files), '' if len(files) == 1 else 's', folder))
    if big:
        log('  %d of them are bigger than %g x %g x %g mm: use the slicer\'s Cut tool on those.' % ((big,) + tuple(build)))
    return True


def make_print(path, args):
    """Step 2: .3dm or .stl -> 3D-printable STL files at actual size (mm).
    args.split: 'object' (one file per Rhino object / separate STL piece), 'layer', or None (cut the whole
    model on a grid). args.cut: printer size in mm; parts bigger than it are cut into pieces that fit."""
    import print_cut
    log('3D print files from %s (%s)' % (path, mb(path)))
    split, build = getattr(args, 'split', None), getattr(args, 'cut', None)
    if path.lower().endswith('.stl'):
        model = print_cut.load_stl(path, by_part=split == 'object' or not split, log=log)  # grid: each piece solid on its own
        if split == 'layer':
            split = 'object'  # an STL has no layers: it is one part, or its separate pieces
    else:
        model = _load(path, args, by_object=split == 'object' or getattr(args, 'as3mf', False)
                       or getattr(args, 'drop_hidden', False))
    model['lines'] = []  # printers need surfaces only
    if not model['groups']:
        log('  No 3D surfaces were found.')
        return False
    base = os.path.splitext(os.path.basename(path))[0]
    if path.lower().endswith('.stl'):
        base += '_stl'  # keeps "model.stl" and "model.3dm" from writing into the same folder
    out_dir = _out_dir(path, args)
    if getattr(args, 'drop_hidden', False):
        print_cut.remove_hidden(model, log)
    solid = getattr(args, 'solid', None)
    if solid:
        log('  Making every part a closed solid (filling holes; single surfaces get %g mm)...' % solid)
        print_cut.make_solid(model, solid, log)
    if getattr(args, 'as3mf', False):  # no cutting: whole parts in 3MF, to split or cut in the slicer
        print_cut.report(model, log, build or (250, 250, 250), grid=False)
        return _print_3mf(model, out_dir, base, split, getattr(args, 'flat', False), build or (250, 250, 250))
    if split:
        print_cut.report(model, log, build or (250, 250, 250), grid=False)
        return bool(print_cut.write_parts(model, out_dir, base, split, build, log, flat=getattr(args, 'flat', False),
                                         close=bool(solid)))
    build = build or (250, 250, 250)
    log('  Cutting the whole model into pieces that fit %g x %g x %g mm...' % tuple(build))
    return bool(print_cut.cut(model, out_dir, base, build, log, close=bool(solid), flat=getattr(args, 'flat', False)))


def parse_size(text):
    parts = [float(v) for v in text.lower().replace('*', 'x').split('x')]
    if len(parts) == 1:
        parts *= 3
    if len(parts) != 3 or min(parts) <= 0:
        raise argparse.ArgumentTypeError('use a size like 250x250x250 (mm)')
    return tuple(parts)


def main():
    ap = argparse.ArgumentParser(description='Convert Rhino .3dm files to DAE / OBJ / STL, or (with --parts / --cut) '
                                             'make 3D-print STL files from .3dm or .stl files, on this computer.')
    ap.add_argument('files', nargs='+', help='.3dm files, or .stl files for --parts/--cut (wildcards OK)')
    ap.add_argument('--formats', default='dae', help='comma list of dae, obj, stl, 3mf (default: dae). 3MF is always in mm, one part per Rhino object')
    ap.add_argument('--units', default='auto', choices=['auto'] + sorted(UNIT_BY_NAME), help='output units (default: same as the Rhino file)')
    ap.add_argument('--hidden', action='store_true', help='include hidden objects and hidden layers')
    ap.add_argument('--curves', action='store_true', help='include curves as edges (DAE only)')
    ap.add_argument('--subd', type=int, default=2, help='SubD smoothness level (default 2)')
    ap.add_argument('--out', help='output folder (default: next to each .3dm)')
    ap.add_argument('--layers', type=lambda t: [x.strip() for x in t.split(';') if x.strip()], metavar='"A;B::C"',
                    help='only convert these Rhino layers (full paths, separated by ;). A parent layer includes its sub-layers. '
                         'Use --list-layers to see them.')
    ap.add_argument('--each', choices=['layer', 'object'],
                    help='Convert step: write one file per Rhino layer, or per Rhino object, into a folder.')
    ap.add_argument('--parts', choices=['object', 'layer'], dest='split',
                    help='3D print step: one STL per Rhino object (for an STL: per separate piece) or per layer, '
                         'actual size in mm. With --cut, parts bigger than that size are cut into pieces that fit.')
    ap.add_argument('--solid', type=float, metavar='MM', nargs='?', const=2.0,
                    help='3D print step: make every part a closed solid first. Open objects are closed and filled; '
                         'single surfaces (no volume) are given this thickness in mm (default 2).')
    ap.add_argument('--as3mf', action='store_true',
                    help='3D print step: save whole parts as 3MF (one per part, or one for the model) instead of '
                         'cutting them, to split or cut in the slicer.')
    ap.add_argument('--drop-hidden', action='store_true',
                    help='3D print step: leave out whole parts that cannot be seen from above or the sides '
                         '(the finished model is never seen from below). Saves filament.')
    ap.add_argument('--flat', action='store_true',
                    help='3D print step with --parts: lay each part flat (biggest face down, turned to need the '
                         'fewest pieces) before checking the size and cutting.')
    ap.add_argument('--list-layers', action='store_true', help='just list the layers in each file and stop')
    ap.add_argument('--cut', type=parse_size, metavar='WxDxH',
                    help='3D print step: printer size in mm (e.g. 250x250x250 for a Bambu Lab printer). Without --parts '
                         'the whole model is cut on a grid; with --parts only parts bigger than this are cut.')
    args = ap.parse_args()

    paths = []
    for f in args.files:
        paths += sorted(glob.glob(f)) or [f]
    ok = True
    for p in paths:
        try:
            if args.list_layers:
                log(p)
                for name, n, vis in scan_layers(p):
                    log('  %-60s %6d objects%s' % (name, n, '' if vis else '  (hidden)'))
                continue
            if args.split or args.cut or args.as3mf or p.lower().endswith('.stl'):
                ok = make_print(p, args) and ok
            else:
                ok = convert(p, args) and ok
        except (ValueError, OSError) as e:
            log('  Could not convert: %s' % e)
            ok = False
        except MemoryError:
            log('  Ran out of memory. Close other programs, or split the model in Rhino (Export Selected).')
            ok = False
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
