#!/usr/bin/env python3
"""Rhino File Convertor: window app for rhino_to_sketchup.py.

Pick .3dm files, choose formats, convert. Runs entirely on this computer, so
large files (hundreds of MB) work as long as there is enough RAM (about 2x the
file size). The conversion runs in a separate process so the window stays
responsive while the Rhino reader is busy.

Run with arguments to use it from the command line instead, e.g.
    RhinoFileConvertor.exe --cli model.3dm --formats obj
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


def open_folder(path):
    if sys.platform.startswith('win'):
        os.startfile(path)  # noqa: S606 - opens Explorer on a folder we wrote
    elif sys.platform == 'darwin':
        subprocess.Popen(['open', path])
    else:
        subprocess.Popen(['xdg-open', path])


def run_job(files, args, q):
    """Runs in a child process: the Rhino reader holds Python's lock while it
    works, which would freeze the window if it ran in the same process."""
    conv._log_sink = lambda m: q.put(('log', m))
    ok_all, last = True, None
    for p in files:
        try:
            ok = conv.convert(p, args)
            if ok:
                last = args.out or os.path.dirname(os.path.abspath(p))
            ok_all = ok_all and ok
        except MemoryError:
            q.put(('log', '  Ran out of memory. Close other programs, or split the model in Rhino (Export Selected).'))
            ok_all = False
        except Exception as e:  # show any reader/writer problem in the log instead of crashing
            q.put(('log', '  Could not convert: %s' % e))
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
        ttk.Label(self, text='Tick the parts (Rhino layers) to convert and cut.\n'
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


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP)
        self.minsize(640, 660)
        self.files = []
        self.layer_cache = {}  # path -> [(name, count, visible)]
        self.choice = {}       # path -> list of chosen layer names (missing = all visible layers)
        self.scan = None
        self.out_dir = None  # None = next to each .3dm
        self.last_out = None
        self.msgs = None
        self.proc = None
        self.busy = False

        pad = {'padx': 12, 'pady': 6}
        root = ttk.Frame(self)
        root.pack(fill='both', expand=True)

        # 1. files
        f1 = ttk.LabelFrame(root, text='1. Rhino files')
        f1.pack(fill='x', **pad)
        self.listbox = tk.Listbox(f1, height=5, activestyle='none')
        self.listbox.pack(fill='x', padx=8, pady=(8, 4))
        row = ttk.Frame(f1)
        row.pack(fill='x', padx=8, pady=(0, 8))
        ttk.Button(row, text='Add .3dm files…', command=self.add_files).pack(side='left')
        ttk.Button(row, text='Clear', command=self.clear_files).pack(side='left', padx=6)
        self.parts_btn = ttk.Button(row, text='Choose parts…', command=self.choose_parts)
        self.parts_btn.pack(side='left')
        ttk.Label(row, text='  pick which Rhino layers to convert', foreground='#555').pack(side='left')

        # 2. output
        f2 = ttk.LabelFrame(root, text='2. Output')
        f2.pack(fill='x', **pad)
        fmts = ttk.Frame(f2)
        fmts.pack(fill='x', padx=8, pady=(8, 2))
        ttk.Label(fmts, text='Formats:').pack(side='left')
        self.v_obj = tk.BooleanVar(value=True)
        self.v_dae = tk.BooleanVar(value=False)
        self.v_stl = tk.BooleanVar(value=False)
        ttk.Checkbutton(fmts, text='OBJ (+ .mtl)', variable=self.v_obj).pack(side='left', padx=(8, 0))
        ttk.Checkbutton(fmts, text='DAE (SketchUp COLLADA)', variable=self.v_dae).pack(side='left', padx=(8, 0))
        ttk.Checkbutton(fmts, text='STL', variable=self.v_stl).pack(side='left', padx=(8, 0))

        urow = ttk.Frame(f2)
        urow.pack(fill='x', padx=8, pady=2)
        ttk.Label(urow, text='Units:').pack(side='left')
        self.v_units = tk.StringVar(value=UNITS[0])
        ttk.Combobox(urow, textvariable=self.v_units, values=UNITS, state='readonly', width=22).pack(side='left', padx=8)

        orow = ttk.Frame(f2)
        orow.pack(fill='x', padx=8, pady=(2, 8))
        ttk.Label(orow, text='Save to:').pack(side='left')
        self.out_label = ttk.Label(orow, text='Same folder as each .3dm file', foreground='#555')
        self.out_label.pack(side='left', padx=8)
        ttk.Button(orow, text='Change…', command=self.pick_out).pack(side='right')

        # 3. options
        f3 = ttk.LabelFrame(root, text='3. Options')
        f3.pack(fill='x', **pad)
        self.v_hidden = tk.BooleanVar(value=False)
        self.v_curves = tk.BooleanVar(value=False)
        ttk.Checkbutton(f3, text='Include hidden objects and hidden layers', variable=self.v_hidden).pack(anchor='w', padx=8, pady=(8, 0))
        ttk.Checkbutton(f3, text='Include curves as edges (DAE only)', variable=self.v_curves).pack(anchor='w', padx=8, pady=(0, 8))

        # 4. 3d printing
        f4 = ttk.LabelFrame(root, text='4. 3D printing (optional)')
        f4.pack(fill='x', **pad)
        self.v_cut = tk.BooleanVar(value=False)
        ttk.Checkbutton(f4, text='Cut into pieces that fit my 3D printer (actual size, STL in mm)',
                        variable=self.v_cut).pack(anchor='w', padx=8, pady=(8, 2))
        prow = ttk.Frame(f4)
        prow.pack(fill='x', padx=8, pady=(0, 8))
        ttk.Label(prow, text='Largest piece (mm):').pack(side='left')
        self.v_bx, self.v_by, self.v_bz = tk.StringVar(value='250'), tk.StringVar(value='250'), tk.StringVar(value='250')
        for i, v in enumerate((self.v_bx, self.v_by, self.v_bz)):
            if i:
                ttk.Label(prow, text='x').pack(side='left', padx=2)
            ttk.Entry(prow, textvariable=v, width=6, justify='center').pack(side='left', padx=(6 if not i else 0, 0))
        ttk.Label(prow, text='  (Bambu Lab: 250 x 250 x 250)', foreground='#555').pack(side='left')

        # go
        grow = ttk.Frame(root)
        grow.pack(fill='x', **pad)
        self.go = ttk.Button(grow, text='Convert', command=self.go_or_stop)
        self.go.pack(side='left', ipadx=16, ipady=4)
        self.open_btn = ttk.Button(grow, text='Open output folder', command=lambda: open_folder(self.last_out), state='disabled')
        self.open_btn.pack(side='left', padx=8)
        self.bar = ttk.Progressbar(grow, mode='indeterminate')
        self.bar.pack(side='left', fill='x', expand=True, padx=(8, 0))

        # log
        lf = ttk.Frame(root)
        lf.pack(fill='both', expand=True, padx=12, pady=(0, 12))
        self.log = tk.Text(lf, height=12, wrap='word', state='disabled', font=('Consolas', 9) if sys.platform.startswith('win') else None)
        sb = ttk.Scrollbar(lf, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        sb.pack(side='right', fill='y')
        self.log.pack(side='left', fill='both', expand=True)

        self.write('Add one or more .3dm files, pick the formats, then press Convert.\n'
                   'Large files are fine; they need free memory of about twice the file size.')
        self.after(100, self.pump)

    # ---- ui helpers
    def write(self, msg):
        self.log.configure(state='normal')
        self.log.insert('end', msg + '\n')
        self.log.see('end')
        self.log.configure(state='disabled')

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
                # the worker ended without reporting: usually Windows ran out of memory
                code = self.proc.exitcode
                self.write('  The conversion stopped unexpectedly (code %s). This usually means the computer ran out of '
                           'memory: close other programs, or split the model in Rhino (Export Selected).' % code)
                self.finish((False, None))
        self.after(100, self.pump)

    def label(self, p):
        size = os.path.getsize(p) / 1048576
        t = '%s   (%.0f MB)' % (os.path.basename(p), size)
        if p in self.choice:
            t += '   - %d of %d layers chosen' % (len(self.choice[p]), len(self.layer_cache.get(p, [])))
        return t

    def refresh_list(self):
        sel = self.listbox.curselection()
        self.listbox.delete(0, 'end')
        for p in self.files:
            self.listbox.insert('end', self.label(p))
        for i in sel:
            self.listbox.selection_set(i)

    def add_files(self):
        paths = filedialog.askopenfilenames(title='Choose Rhino files', filetypes=[('Rhino 3D models', '*.3dm'), ('All files', '*.*')])
        for p in paths:
            if p not in self.files:
                self.files.append(p)
        self.refresh_list()
        if len(self.files) == 1:
            self.listbox.selection_set(0)

    def clear_files(self):
        self.files = []
        self.choice = {}
        self.listbox.delete(0, 'end')

    def choose_parts(self):
        if self.busy or self.scan:
            return
        sel = self.listbox.curselection()
        if not sel and len(self.files) == 1:
            sel = (0,)
        if not sel:
            messagebox.showinfo(APP, 'Add a .3dm file first, then click it in the list.' if not self.files
                                else 'Click a file in the list first.')
            return
        path = self.files[sel[0]]
        if path in self.layer_cache:
            self.show_parts(path)
            return
        self.write('Reading the layers of %s (a big file takes a few seconds)...' % os.path.basename(path))
        self.parts_btn.configure(state='disabled')
        self.go.configure(state='disabled')
        self.bar.start(12)
        q = mp.Queue()
        proc = mp.Process(target=scan_job, args=(path, q), daemon=True)
        proc.start()
        self.scan = (path, q, proc)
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
        self.parts_btn.configure(state='normal')
        self.go.configure(state='normal')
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
            self.refresh_list()

    def pick_out(self):
        d = filedialog.askdirectory(title='Save converted files to')
        if d:
            self.out_dir = d
            self.out_label.configure(text=d)

    # ---- convert
    def go_or_stop(self):
        if self.busy:
            self.stop()
        else:
            self.start()

    def stop(self):
        if self.proc is not None and self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(5)
        self.write('Stopped.')
        self.finish((False, None), quiet=True)

    def start(self):
        if not self.files:
            messagebox.showinfo(APP, 'Add at least one .3dm file first.')
            return
        fmts = [n for n, v in (('obj', self.v_obj), ('dae', self.v_dae), ('stl', self.v_stl)) if v.get()]
        cut = None
        if self.v_cut.get():
            try:
                cut = tuple(float(v.get()) for v in (self.v_bx, self.v_by, self.v_bz))
                if min(cut) <= 0:
                    raise ValueError
            except ValueError:
                messagebox.showinfo(APP, 'Type the largest piece size as three numbers in mm, e.g. 250, 250, 250.')
                return
        if not fmts and not cut:
            messagebox.showinfo(APP, 'Tick at least one format, or tick the 3D printing option.')
            return
        u = self.v_units.get()
        args = argparse.Namespace(formats=','.join(fmts), units='auto' if u == UNITS[0] else u, cut=cut,
                                  layers={p: list(v) for p, v in self.choice.items()},
                                  hidden=self.v_hidden.get(), curves=self.v_curves.get(), subd=2, out=self.out_dir)
        self.busy = True
        self.go.configure(text='Stop')
        self.open_btn.configure(state='disabled')
        self.bar.start(12)
        self.write('')
        self.msgs = mp.Queue()
        self.proc = mp.Process(target=run_job, args=(list(self.files), args, self.msgs), daemon=True)
        self.proc.start()

    def finish(self, result, quiet=False):
        ok, last = result
        self.busy = False
        self.proc = None
        self.msgs = None
        self.bar.stop()
        self.go.configure(text='Convert')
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
