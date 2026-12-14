#!/usr/bin/env python3
"""Rhino File Convertor: window app for rhino_to_sketchup.py.

Two separate steps, each on its own tab:
  1. Convert file  - Rhino .3dm to OBJ / DAE / STL.
  2. 3D print      - .3dm or .stl files to printable STL files at actual size (mm):
                     one file per part, and parts too big for the printer cut into pieces.
Both take a batch of files. Everything runs on this computer; the work runs in a
separate process so the window stays responsive.

Run with arguments to use it from the command line instead, e.g.
    RhinoFileConvertor.exe --cli model.3dm --formats obj
    RhinoFileConvertor.exe --cli model.3dm --parts object --cut 250x250x250
"""
import argparse
import multiprocessing as mp
import os
import queue
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import rhino_to_sketchup as conv

APP = 'Rhino File Convertor'
UNITS = ['Same as Rhino file', 'millimeter', 'centimeter', 'meter', 'inch', 'foot']
SPLITS = [('object', 'One file per part (each Rhino object, or each separate piece of an STL)'),
          ('layer', 'One file per Rhino layer'),
          (None, 'Whole model, cut on a grid of printer-sized blocks')]


def open_folder(path):
    if sys.platform.startswith('win'):
        os.startfile(path)  # noqa: S606 - opens Explorer on a folder we wrote
    elif sys.platform == 'darwin':
        subprocess.Popen(['open', path])
    else:
        subprocess.Popen(['xdg-open', path])


def run_job(kind, files, args, q):
    """Runs in a child process: the Rhino reader holds Python's lock while it
    works, which would freeze the window if it ran in the same process."""
    conv._log_sink = lambda m: q.put(('log', m))
    step = conv.convert if kind == 'convert' else conv.make_print
    ok_all, last = True, None
    for n, p in enumerate(files, 1):
        if len(files) > 1:
            q.put(('log', '[%d of %d]' % (n, len(files))))
        try:
            ok = step(p, args)
            if ok:
                last = args.out or os.path.dirname(os.path.abspath(p))
            ok_all = ok_all and ok
        except MemoryError:
            q.put(('log', '  Ran out of memory. Close other programs, or split the model in Rhino (Export Selected).'))
            ok_all = False
        except Exception as e:  # show any reader/writer problem in the log instead of crashing
            q.put(('log', '  Could not do this file: %s' % e))
            ok_all = False
    q.put(('done', (ok_all, last)))


def scan_job(path, q):
    try:
        q.put(('layers', conv.scan_layers(path)))
    except Exception as e:  # shown to the user
        q.put(('error', str(e)))


class PartsDialog(tk.Toplevel):
    """Tick which Rhino layers to convert. Ticking a layer ticks its sub-layers."""

    def __init__(self, parent, fname, layers, chosen):
        super().__init__(parent)
        self.title('Choose parts - ' + fname)
        self.transient(parent)
        self.geometry('560x520')
        self.result = None
        ttk.Label(self, text='Tick the parts (Rhino layers) to use.\n'
                             'Ticking a layer also ticks its sub-layers.', justify='left').pack(anchor='w', padx=12, pady=(12, 6))
        top = ttk.Frame(self)
        top.pack(fill='x', padx=12)
        ttk.Button(top, text='Select all', command=lambda: self.set_all(True)).pack(side='left')
        ttk.Button(top, text='Select none', command=lambda: self.set_all(False)).pack(side='left', padx=6)

        box = ttk.Frame(self, relief='sunken', borderwidth=1)
        box.pack(fill='both', expand=True, padx=12, pady=8)
        canvas = tk.Canvas(box, highlightthickness=0, background='white')
        sb = ttk.Scrollbar(box, command=canvas.yview)
        inner = tk.Frame(canvas, background='white')
        inner.bind('<Configure>', lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.create_window((0, 0), window=inner, anchor='nw')
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side='right', fill='y')
        canvas.pack(side='left', fill='both', expand=True)
        canvas.bind_all('<MouseWheel>', lambda e: canvas.yview_scroll(int(-e.delta / 120), 'units'))
        self.bind('<Destroy>', lambda e: e.widget is self and canvas.unbind_all('<MouseWheel>'))

        self.vars = {}
        for name, count, visible in layers:
            depth = name.count('::')
            label = name.split('::')[-1] + '   (%d object%s)' % (count, '' if count == 1 else 's')
            if not visible:
                label += '   hidden in Rhino'
            v = tk.BooleanVar(value=(name in chosen) if chosen is not None else visible)
            tk.Checkbutton(inner, text=label, variable=v, anchor='w', background='white', activebackground='white',
                           borderwidth=0, highlightthickness=0,
                           command=lambda n=name, v=v: self.cascade(n, v.get())).pack(fill='x', padx=(8 + 22 * depth, 8))
            self.vars[name] = v

        bot = ttk.Frame(self)
        bot.pack(fill='x', padx=12, pady=(0, 12))
        ttk.Button(bot, text='OK', command=self.ok).pack(side='right')
        ttk.Button(bot, text='Cancel', command=self.destroy).pack(side='right', padx=6)
        self.grab_set()

    def cascade(self, name, on):
        for n, v in self.vars.items():
            if n.startswith(name + '::'):
                v.set(on)

    def set_all(self, on):
        for v in self.vars.values():
            v.set(on)

    def ok(self):
        picked = [n for n, v in self.vars.items() if v.get()]
        if not picked:
            messagebox.showinfo(APP, 'Tick at least one part.', parent=self)
            return
        self.result = picked
        self.destroy()


class FileList(ttk.LabelFrame):
    """A batch of input files with Add / Remove / Clear / Choose parts."""

    def __init__(self, parent, app, title, types, hint):
        super().__init__(parent, text=title)
        self.app, self.types, self.files = app, types, []
        self.listbox = tk.Listbox(self, height=5, activestyle='none', selectmode='extended')
        self.listbox.pack(fill='x', padx=8, pady=(8, 4))
        row = ttk.Frame(self)
        row.pack(fill='x', padx=8, pady=(0, 8))
        ttk.Button(row, text='Add files…', command=self.add).pack(side='left')
        ttk.Button(row, text='Remove', command=self.remove).pack(side='left', padx=(6, 0))
        ttk.Button(row, text='Clear', command=self.clear).pack(side='left', padx=6)
        self.parts_btn = ttk.Button(row, text='Choose parts…', command=self.choose)
        self.parts_btn.pack(side='left')
        ttk.Label(row, text='  ' + hint, foreground='#555').pack(side='left')

    def label(self, p):
        t = '%s   (%.0f MB)' % (os.path.basename(p), os.path.getsize(p) / 1048576)
        if p in self.app.choice:
            t += '   - %d of %d layers chosen' % (len(self.app.choice[p]), len(self.app.layer_cache.get(p, [])))
        return t

    def refresh(self):
        sel = self.listbox.curselection()
        self.listbox.delete(0, 'end')
        for p in self.files:
            self.listbox.insert('end', self.label(p))
        for i in sel:
            self.listbox.selection_set(i)

    def add(self):
        paths = filedialog.askopenfilenames(title='Choose files (hold Ctrl or Shift to pick several)', filetypes=self.types)
        for p in paths:
            if p not in self.files:
                self.files.append(p)
        self.refresh()
        if len(self.files) == 1:
            self.listbox.selection_set(0)

    def remove(self):
        for i in reversed(self.listbox.curselection()):
            del self.files[i]
        self.refresh()

    def clear(self):
        self.files = []
        self.refresh()

    def choose(self):
        sel = self.listbox.curselection()
        if not sel and len(self.files) == 1:
            sel = (0,)
        if not sel:
            messagebox.showinfo(APP, 'Add a file first, then click it in the list.' if not self.files
                                else 'Click a .3dm file in the list first.')
            return
        path = self.files[sel[0]]
        if not path.lower().endswith('.3dm'):
            messagebox.showinfo(APP, 'Choosing parts works on Rhino .3dm files. An STL has no layers: use '
                                     '"One file per part" to split it into its separate pieces.')
            return
        self.app.choose_parts(path, self)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP)
        self.minsize(680, 720)
        self.layer_cache = {}  # path -> [(name, count, visible)]
        self.choice = {}       # path -> chosen layer names (missing = all visible layers)
        self.scan = None
        self.out_dir = None    # None = next to each input file
        self.last_out = None
        self.msgs = None
        self.proc = None
        self.busy = None       # 'convert' or 'print' while working

        pad = {'padx': 10, 'pady': 5}
        root = ttk.Frame(self)
        root.pack(fill='both', expand=True)
        tabs = ttk.Notebook(root)
        tabs.pack(fill='x', padx=10, pady=(10, 4))

        # ---- step 1: convert
        t1 = ttk.Frame(tabs)
        tabs.add(t1, text='  1. Convert file  ')
        self.conv_files = FileList(t1, self, 'Rhino files (.3dm)', [('Rhino 3D models', '*.3dm'), ('All files', '*.*')],
                                   'pick which layers to convert')
        self.conv_files.pack(fill='x', **pad)
        f = ttk.LabelFrame(t1, text='Output')
        f.pack(fill='x', **pad)
        r = ttk.Frame(f)
        r.pack(fill='x', padx=8, pady=(8, 2))
        ttk.Label(r, text='Formats:').pack(side='left')
        self.v_obj, self.v_dae, self.v_stl = tk.BooleanVar(value=True), tk.BooleanVar(value=False), tk.BooleanVar(value=False)
        ttk.Checkbutton(r, text='OBJ (+ .mtl)', variable=self.v_obj).pack(side='left', padx=(8, 0))
        ttk.Checkbutton(r, text='DAE (SketchUp COLLADA)', variable=self.v_dae).pack(side='left', padx=(8, 0))
        ttk.Checkbutton(r, text='STL', variable=self.v_stl).pack(side='left', padx=(8, 0))
        self.v_3mf = tk.BooleanVar(value=False)
        ttk.Checkbutton(r, text='3MF (each object a part)', variable=self.v_3mf).pack(side='left', padx=(8, 0))
        r = ttk.Frame(f)
        r.pack(fill='x', padx=8, pady=2)
        ttk.Label(r, text='Units:').pack(side='left')
        self.v_units = tk.StringVar(value=UNITS[0])
        ttk.Combobox(r, textvariable=self.v_units, values=UNITS, state='readonly', width=22).pack(side='left', padx=8)
        r = ttk.Frame(f)
        r.pack(fill='x', padx=8, pady=(4, 0))
        ttk.Label(r, text='Files:').pack(side='left')
        self.v_each = tk.StringVar(value='')
        for val, text in (('', 'One file for the whole model'), ('layer', 'One file per Rhino layer'),
                          ('object', 'One file per Rhino object')):
            ttk.Radiobutton(r, text=text, value=val, variable=self.v_each).pack(side='left', padx=(8, 0))
        self.v_hidden = tk.BooleanVar(value=False)
        self.v_curves = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text='Include hidden objects and hidden layers', variable=self.v_hidden).pack(anchor='w', padx=8, pady=(4, 0))
        ttk.Checkbutton(f, text='Include curves as edges (DAE only)', variable=self.v_curves).pack(anchor='w', padx=8, pady=(0, 8))
        self.go_conv = ttk.Button(t1, text='Convert', command=lambda: self.go_or_stop('convert'))
        self.go_conv.pack(anchor='w', padx=10, pady=(4, 10), ipadx=16, ipady=4)

        # ---- step 2: 3d print
        t2 = ttk.Frame(tabs)
        tabs.add(t2, text='  2. 3D print pieces  ')
        self.print_files = FileList(t2, self, 'Files to print (.3dm or .stl)',
                                    [('Rhino or STL', '*.3dm *.stl'), ('Rhino 3D models', '*.3dm'), ('STL', '*.stl'), ('All files', '*.*')],
                                    'Rhino files: pick layers')
        self.print_files.pack(fill='x', **pad)
        f = ttk.LabelFrame(t2, text='How to split (actual size, STL in millimetres)')
        f.pack(fill='x', **pad)
        self.v_split = tk.StringVar(value='object')
        for val, text in SPLITS:
            ttk.Radiobutton(f, text=text, value=val or 'grid', variable=self.v_split).pack(anchor='w', padx=8, pady=(4, 0))
        r = ttk.Frame(f)
        r.pack(fill='x', padx=8, pady=(8, 2))
        ttk.Label(r, text='Printer size (mm):').pack(side='left')
        self.v_bx, self.v_by, self.v_bz = tk.StringVar(value='250'), tk.StringVar(value='250'), tk.StringVar(value='250')
        for i, v in enumerate((self.v_bx, self.v_by, self.v_bz)):
            if i:
                ttk.Label(r, text='x').pack(side='left', padx=2)
            ttk.Entry(r, textvariable=v, width=6, justify='center').pack(side='left', padx=(6 if not i else 0, 0))
        ttk.Label(r, text='  (Bambu Lab: 250 x 250 x 250)', foreground='#555').pack(side='left')
        ttk.Label(f, text='Parts that fit the printer are saved whole; bigger ones are cut into pieces that fit.',
                  foreground='#555').pack(anchor='w', padx=8, pady=(0, 4))
        self.v_hidden_p = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text='Include hidden objects and hidden layers (Rhino files)', variable=self.v_hidden_p).pack(anchor='w', padx=8, pady=(0, 4))
        r = ttk.Frame(f)
        r.pack(fill='x', padx=8, pady=(0, 2))
        self.v_solid = tk.BooleanVar(value=True)
        self.v_thick = tk.StringVar(value='2')
        ttk.Checkbutton(r, text='Make every part a closed, filled solid. Single surfaces get',
                        variable=self.v_solid).pack(side='left')
        ttk.Entry(r, textvariable=self.v_thick, width=4, justify='center').pack(side='left', padx=4)
        ttk.Label(r, text='mm thick').pack(side='left')
        self.v_flat = tk.BooleanVar(value=True)
        self.flat_box = ttk.Checkbutton(f, text='Lay flat on the bed: each part before cutting, and every cut piece',
                                        variable=self.v_flat)
        self.flat_box.pack(anchor='w', padx=8, pady=(0, 4))
        self.v_hide = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="Leave out parts that can't be seen from above or the sides (saves filament)",
                        variable=self.v_hide).pack(anchor='w', padx=8, pady=(0, 4))
        self.v_as3mf = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="Don't cut: save each part whole as a 3MF (each Rhino object a part), to split or cut in the slicer",
                        variable=self.v_as3mf).pack(anchor='w', padx=8, pady=(0, 8))
        self.go_print = ttk.Button(t2, text='Make 3D print files', command=lambda: self.go_or_stop('print'))
        self.go_print.pack(anchor='w', padx=10, pady=(4, 10), ipadx=16, ipady=4)

        # ---- shared: save to, progress, log
        r = ttk.Frame(root)
        r.pack(fill='x', padx=12, pady=(2, 2))
        ttk.Label(r, text='Save to:').pack(side='left')
        self.out_label = ttk.Label(r, text='Same folder as each file', foreground='#555')
        self.out_label.pack(side='left', padx=8)
        ttk.Button(r, text='Change…', command=self.pick_out).pack(side='right')
        r = ttk.Frame(root)
        r.pack(fill='x', padx=12, pady=4)
        self.open_btn = ttk.Button(r, text='Open output folder', command=lambda: open_folder(self.last_out), state='disabled')
        self.open_btn.pack(side='left')
        self.bar = ttk.Progressbar(r, mode='indeterminate')
        self.bar.pack(side='left', fill='x', expand=True, padx=(8, 0))
        lf = ttk.Frame(root)
        lf.pack(fill='both', expand=True, padx=12, pady=(0, 12))
        self.log = tk.Text(lf, height=10, wrap='word', state='disabled', font=('Consolas', 9) if sys.platform.startswith('win') else None)
        sb = ttk.Scrollbar(lf, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        sb.pack(side='right', fill='y')
        self.log.pack(side='left', fill='both', expand=True)

        self.write('Step 1 converts Rhino files. Step 2 makes 3D print files from Rhino or STL files.\n'
                   'Add several files at once to do a batch. Large files need free memory of about twice the file size.')
        self.after(100, self.pump)

    # ---- helpers
    def write(self, msg):
        self.log.configure(state='normal')
        self.log.insert('end', msg + '\n')
        self.log.see('end')
        self.log.configure(state='disabled')

    def set_buttons(self):
        for kind, b, text in (('convert', self.go_conv, 'Convert'), ('print', self.go_print, 'Make 3D print files')):
            if self.busy == kind:
                b.configure(text='Stop', state='normal')
            else:
                b.configure(text=text, state='disabled' if (self.busy or self.scan) else 'normal')

    def pump(self):
        if self.msgs is not None:
            try:
                while True:
                    kind, val = self.msgs.get_nowait()
                    if kind == 'log':
                        self.write(val)
                    elif kind == 'done':
                        self.finish(val)
                        break
            except queue.Empty:
                pass
            except (EOFError, OSError):
                pass
            if self.busy and self.proc is not None and not self.proc.is_alive():
                code = self.proc.exitcode
                self.write('  The work stopped unexpectedly (code %s). This usually means the computer ran out of '
                           'memory: close other programs, or choose fewer parts.' % code)
                self.finish((False, None))
        self.after(100, self.pump)

    def pick_out(self):
        d = filedialog.askdirectory(title='Save files to')
        if d:
            self.out_dir = d
            self.out_label.configure(text=d)

    # ---- choose parts (layers)
    def choose_parts(self, path, flist):
        if self.busy or self.scan:
            return
        if path in self.layer_cache:
            self.show_parts(path)
            return
        self.write('Reading the layers of %s (a big file takes a few seconds)...' % os.path.basename(path))
        self.bar.start(12)
        q = mp.Queue()
        proc = mp.Process(target=scan_job, args=(path, q), daemon=True)
        proc.start()
        self.scan = (path, q, proc)
        self.set_buttons()
        self.after(200, self.check_scan)

    def check_scan(self):
        path, q, proc = self.scan
        try:
            kind, val = q.get_nowait()
        except queue.Empty:
            if proc.is_alive():
                self.after(200, self.check_scan)
                return
            kind, val = 'error', 'the reader stopped unexpectedly (out of memory?)'
        self.scan = None
        self.bar.stop()
        self.set_buttons()
        if kind == 'error':
            self.write('  Could not read the layers: %s' % val)
            return
        self.layer_cache[path] = val
        self.write('  %d layers found.' % len(val))
        self.show_parts(path)

    def show_parts(self, path):
        dlg = PartsDialog(self, os.path.basename(path), self.layer_cache[path], self.choice.get(path))
        self.wait_window(dlg)
        if dlg.result is not None:
            self.choice[path] = dlg.result  # exactly what was ticked, hidden layers included
            self.write('  %s: %d of %d layers chosen.' % (os.path.basename(path), len(dlg.result), len(self.layer_cache[path])))
            self.conv_files.refresh()
            self.print_files.refresh()

    # ---- run
    def go_or_stop(self, kind):
        if self.busy:
            self.stop()
        else:
            self.start(kind)

    def stop(self):
        if self.proc is not None and self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(5)
        self.write('Stopped.')
        self.finish((False, None), quiet=True)

    def start(self, kind):
        layers = {p: list(v) for p, v in self.choice.items()}
        if kind == 'convert':
            files = list(self.conv_files.files)
            if not files:
                messagebox.showinfo(APP, 'Add at least one .3dm file first.')
                return
            fmts = [n for n, v in (('obj', self.v_obj), ('dae', self.v_dae), ('stl', self.v_stl), ('3mf', self.v_3mf)) if v.get()]
            if not fmts:
                messagebox.showinfo(APP, 'Tick at least one format.')
                return
            u = self.v_units.get()
            args = argparse.Namespace(formats=','.join(fmts), units='auto' if u == UNITS[0] else u, layers=layers,
                                      hidden=self.v_hidden.get(), curves=self.v_curves.get(), subd=2, out=self.out_dir,
                                      each=self.v_each.get() or None)
        else:
            files = list(self.print_files.files)
            if not files:
                messagebox.showinfo(APP, 'Add at least one .3dm or .stl file first.')
                return
            try:
                cut = tuple(float(v.get()) for v in (self.v_bx, self.v_by, self.v_bz))
                if min(cut) <= 0:
                    raise ValueError
            except ValueError:
                messagebox.showinfo(APP, 'Type the printer size as three numbers in mm, e.g. 250, 250, 250.')
                return
            solid = None
            if self.v_solid.get():
                try:
                    solid = float(self.v_thick.get())
                    if solid <= 0:
                        raise ValueError
                except ValueError:
                    messagebox.showinfo(APP, 'Type the wall thickness for single surfaces in mm, e.g. 2.')
                    return
            split = self.v_split.get()
            args = argparse.Namespace(split=None if split == 'grid' else split, cut=cut, layers=layers,
                                      hidden=self.v_hidden_p.get(), curves=False, subd=2, out=self.out_dir,
                                      solid=solid, flat=self.v_flat.get(), as3mf=self.v_as3mf.get(), drop_hidden=self.v_hide.get())
        self.busy = kind
        self.set_buttons()
        self.open_btn.configure(state='disabled')
        self.bar.start(12)
        self.write('')
        self.msgs = mp.Queue()
        self.proc = mp.Process(target=run_job, args=(kind, files, args, self.msgs), daemon=True)
        self.proc.start()

    def finish(self, result, quiet=False):
        ok, last = result
        self.busy = None
        self.proc = None
        self.msgs = None
        self.bar.stop()
        self.set_buttons()
        if last:
            self.last_out = last
            self.open_btn.configure(state='normal')
        if not quiet:
            self.write('Done.' if ok else 'Finished, with problems: see the messages above.')


if __name__ == '__main__':
    mp.freeze_support()  # needed for the background process inside the packaged .exe
    if len(sys.argv) > 1 and sys.argv[1] == '--cli':
        sys.argv = [sys.argv[0]] + sys.argv[2:]
        conv.main()
    else:
        App().mainloop()
