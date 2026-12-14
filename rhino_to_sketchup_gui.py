#!/usr/bin/env python3
"""Window app for rhino_to_sketchup.py: pick .3dm files, choose formats, convert.

Runs entirely on this computer, so large files (hundreds of MB) work as long as
there is enough RAM (about 2x the file size).
"""
import argparse
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import rhino_to_sketchup as conv

APP = 'Rhino to SketchUp converter'
UNITS = ['Same as Rhino file', 'millimeter', 'centimeter', 'meter', 'inch', 'foot']


def open_folder(path):
    if sys.platform.startswith('win'):
        os.startfile(path)  # noqa: S606 - opens Explorer on a folder we wrote
    elif sys.platform == 'darwin':
        subprocess.Popen(['open', path])
    else:
        subprocess.Popen(['xdg-open', path])


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP)
        self.minsize(620, 560)
        self.files = []
        self.out_dir = None  # None = next to each .3dm
        self.last_out = None
        self.msgs = queue.Queue()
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

        # go
        grow = ttk.Frame(root)
        grow.pack(fill='x', **pad)
        self.go = ttk.Button(grow, text='Convert', command=self.start)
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
        try:
            while True:
                kind, val = self.msgs.get_nowait()
                if kind == 'log':
                    self.write(val)
                elif kind == 'done':
                    self.finish(val)
        except queue.Empty:
            pass
        self.after(100, self.pump)

    def add_files(self):
        paths = filedialog.askopenfilenames(title='Choose Rhino files', filetypes=[('Rhino 3D models', '*.3dm'), ('All files', '*.*')])
        for p in paths:
            if p not in self.files:
                self.files.append(p)
                size = os.path.getsize(p) / 1048576
                self.listbox.insert('end', '%s   (%.0f MB)' % (os.path.basename(p), size))

    def clear_files(self):
        self.files = []
        self.listbox.delete(0, 'end')

    def pick_out(self):
        d = filedialog.askdirectory(title='Save converted files to')
        if d:
            self.out_dir = d
            self.out_label.configure(text=d)

    # ---- convert
    def start(self):
        if self.busy:
            return
        if not self.files:
            messagebox.showinfo(APP, 'Add at least one .3dm file first.')
            return
        fmts = [n for n, v in (('obj', self.v_obj), ('dae', self.v_dae), ('stl', self.v_stl)) if v.get()]
        if not fmts:
            messagebox.showinfo(APP, 'Tick at least one format.')
            return
        u = self.v_units.get()
        args = argparse.Namespace(formats=','.join(fmts), units='auto' if u == UNITS[0] else u,
                                  hidden=self.v_hidden.get(), curves=self.v_curves.get(), subd=2, out=self.out_dir)
        self.busy = True
        self.go.configure(state='disabled')
        self.open_btn.configure(state='disabled')
        self.bar.start(12)
        self.write('')
        threading.Thread(target=self.work, args=(list(self.files), args), daemon=True).start()

    def work(self, files, args):
        conv._log_sink = lambda m: self.msgs.put(('log', m))
        ok_all, last = True, None
        for p in files:
            try:
                ok = conv.convert(p, args)
                if ok:
                    last = args.out or os.path.dirname(os.path.abspath(p))
                ok_all = ok_all and ok
            except MemoryError:
                self.msgs.put(('log', '  Ran out of memory. Close other programs, or split the model in Rhino (Export Selected).'))
                ok_all = False
            except Exception as e:  # show any reader/writer problem in the log instead of crashing
                self.msgs.put(('log', '  Could not convert: %s' % e))
                ok_all = False
        self.msgs.put(('done', (ok_all, last)))

    def finish(self, result):
        ok, last = result
        self.busy = False
        self.bar.stop()
        self.go.configure(state='normal')
        if last:
            self.last_out = last
            self.open_btn.configure(state='normal')
        self.write('Done.' if ok else 'Finished, with problems: see the messages above.')


if __name__ == '__main__':
    App().mainloop()
