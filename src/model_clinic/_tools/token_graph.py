"""Desktop explorer for the tokenizer and embedding tables of a checkpoint."""

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:  # Tk is optional: the default window is now the browser workspace
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
except ImportError:  # e.g. a Python build without Tk
    tk = filedialog = messagebox = ttk = None

from .checkpoint import Checkpoint
from .tokens import write_checkpoint


class GraphWindow:
    def __init__(self, root, source):
        self.root = root
        self.checkpoint = None
        self.selection = None
        self.neighbors = []
        self.edited = False
        self.pending = None
        self.worker = ThreadPoolExecutor(max_workers=1)

        root.title("Model Clinic | Token Graph")
        root.configure(background="#10141c")
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", background="#10141c", foreground="#e2e8f0",
                        font=("Segoe UI", 10))
        style.configure("TButton", background="#242d3d", foreground="#f1f5f9",
                        borderwidth=0, padding=(12, 7))
        style.map("TButton", background=[("active", "#35435a")],
                  foreground=[("disabled", "#758197")])
        style.configure("Accent.TButton", background="#8bd6c4", foreground="#132621")
        style.map("Accent.TButton",
                  background=[("disabled", "#242d3d"), ("active", "#acf3df")],
                  foreground=[("disabled", "#758197")])
        style.configure("TEntry", fieldbackground="#192131", foreground="#f1f5f9",
                        insertcolor="#f1f5f9", padding=6)
        style.configure("TCombobox", fieldbackground="#192131", arrowcolor="#c8d2e2",
                        padding=5)
        style.map("TCombobox", fieldbackground=[("readonly", "#192131")],
                  foreground=[("readonly", "#f1f5f9")])
        style.configure("Horizontal.TProgressbar", background="#8bd6c4",
                        troughcolor="#242d3d", borderwidth=0)
        root.geometry("1120x720")
        root.minsize(800, 560)
        root.protocol("WM_DELETE_WINDOW", self.close)

        shell = ttk.Frame(root, padding=16)
        shell.pack(fill="both", expand=True)
        ttk.Label(shell, text="Token Graph", font=("TkDefaultFont", 20, "bold")).pack(anchor="w")
        model_bar = ttk.Frame(shell)
        model_bar.pack(fill="x", pady=(12, 8))
        self.source = ttk.Entry(model_bar)
        self.source.insert(0, source or "")
        self.source.pack(side="left", fill="x", expand=True)
        self.source.bind("<Return>", lambda _event: self.load())
        self.browse_button = ttk.Button(model_bar, text="Browse", command=self.browse)
        self.browse_button.pack(side="left", padx=6)
        self.load_button = ttk.Button(model_bar, text="Load checkpoint", style="Accent.TButton", command=self.load)
        self.load_button.pack(side="left")

        body = ttk.Panedwindow(shell, orient="horizontal")
        body.pack(fill="both", expand=True)
        graph = ttk.Frame(body, padding=(0, 0, 8, 0))
        details = ttk.Frame(body, padding=(8, 0, 0, 0))
        body.add(graph, weight=3)
        body.add(details, weight=2)

        search = ttk.Frame(graph)
        search.pack(fill="x", pady=(0, 8))
        self.query = ttk.Entry(search)
        self.query.pack(side="left", fill="x", expand=True)
        self.query.bind("<Return>", lambda _event: self.find())
        self.find_button = ttk.Button(search, text="Find token", command=self.find)
        self.find_button.pack(side="left", padx=6)
        self.table = ttk.Combobox(search, values=("input", "output"), state="readonly", width=8)
        self.table.set("input")
        self.table.pack(side="left")
        self.table.bind("<<ComboboxSelected>>", self.change_table)

        self.canvas = tk.Canvas(graph, background="#111827", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _event: self.draw())
        ttk.Label(graph, text="Links show cosine similarity. Click a token to explore its neighbors.").pack(
            anchor="w", pady=(6, 0)
        )

        self.title = ttk.Label(details, text="Token inspector", font=("TkDefaultFont", 13, "bold"))
        self.title.pack(anchor="w")
        self.description = ttk.Label(details, wraplength=335)
        self.description.pack(anchor="w", pady=(5, 10))
        editor = ttk.Frame(details)
        editor.pack(fill="both", expand=True)
        scroll = ttk.Scrollbar(editor)
        scroll.pack(side="right", fill="y")
        self.vector = tk.Text(
            editor, wrap="word", width=38, height=12, undo=True,
            background="#151c29", foreground="#dce7f6", insertbackground="#e2e8f0",
            selectbackground="#39536a", relief="flat", padx=12, pady=10,
            font=("Consolas", 10), yscrollcommand=scroll.set,
        )
        scroll.configure(command=self.vector.yview)
        self.vector.pack(fill="both", expand=True)
        self.vector.edit_modified(False)
        buttons = ttk.Frame(details)
        buttons.pack(fill="x", pady=(8, 0))
        self.apply_button = ttk.Button(buttons, text="Apply vector", style="Accent.TButton", command=self.apply)
        self.apply_button.pack(side="left")
        self.save_button = ttk.Button(buttons, text="Save checkpoint copy", command=self.save)
        self.save_button.pack(side="right")
        self.status = ttk.Label(shell, text="Enter a local checkpoint folder or Hugging Face model ID.")
        self.progress = ttk.Progressbar(shell, mode="indeterminate", length=130)
        self.progress.pack(side="right", pady=(10, 0))
        self.status.pack(side="left", fill="x", expand=True, pady=(10, 0))
        self.update_controls()
        if source:
            root.after(0, self.load)

    def update_controls(self):
        idle = self.pending is None
        ready = idle and self.checkpoint is not None
        selected = ready and self.selection is not None
        for widget, enabled in (
            (self.browse_button, idle), (self.load_button, idle),
            (self.find_button, ready), (self.apply_button, selected),
            (self.save_button, ready and self.edited),
        ):
            widget.state(["!disabled" if enabled else "disabled"])
        self.table.configure(state="readonly" if ready else "disabled")
        self.vector.configure(state="normal" if selected else "disabled")

    def submit(self, label, action, done):
        if self.pending is not None:
            return
        self.status.configure(text=label)
        self.activity = label.rstrip(".")
        self.activity_start = time.monotonic()
        self.progress.start(14)
        self.pending = self.worker.submit(action)
        self.update_controls()
        self.root.after(75, self.poll, done)

    def poll(self, done):
        if not self.pending.done():
            elapsed = int(time.monotonic() - self.activity_start)
            self.status.configure(text=f"{self.activity}  ·  {elapsed}s")
            self.root.after(75, self.poll, done)
            return
        future, self.pending = self.pending, None
        self.progress.stop()
        try:
            done(future.result())
        except Exception as error:
            if self.selection:
                self.table.set(self.selection[0])
            self.status.configure(text="Operation failed.")
            messagebox.showerror("Model Clinic", str(error), parent=self.root)
        finally:
            self.update_controls()

    def browse(self):
        folder = filedialog.askdirectory(parent=self.root)
        if folder:
            self.source.delete(0, "end")
            self.source.insert(0, folder)

    def discard_draft(self):
        return not self.vector.edit_modified() or messagebox.askyesno(
            "Unapplied vector", "Discard the unapplied vector changes?", parent=self.root
        )

    def load(self):
        source = self.source.get().strip()
        if not source or self.pending is not None or not self.discard_draft():
            return
        if self.edited and not messagebox.askyesno(
            "Load another checkpoint", "Discard the edits in this session?", parent=self.root
        ):
            return

        def loaded(checkpoint):
            self.checkpoint = checkpoint
            self.selection = None
            self.edited = False
            self.query.delete(0, "end")
            self.render_editor("")
            self.title.configure(text="Token inspector")
            self.description.configure(text="")
            self.draw()
            if not checkpoint.labels:
                self.description.configure(text="This checkpoint has an empty vocabulary.")
                self.status.configure(text="This checkpoint has an empty vocabulary.")
                return
            candidates = checkpoint.tokenizer.encode("hello", add_special_tokens=False) or []
            token_id = next((i for i in candidates if i in checkpoint.labels), min(checkpoint.labels))
            self.query.insert(0, f"#{token_id}")
            self.table.set("input")
            self.find()

        self.submit("Loading checkpoint...", lambda: Checkpoint(source), loaded)

    def find(self):
        if self.checkpoint is None or self.pending is not None:
            return
        query = self.query.get()
        self.inspect(lambda: self.checkpoint.resolve(query))

    def change_table(self, _event):
        if self.selection:
            token_id = self.selection[1]
            self.inspect(lambda: token_id)

    def inspect(self, resolve):
        if self.pending is not None:
            return
        if not self.discard_draft():
            if self.selection:
                self.table.set(self.selection[0])
            return
        table = self.table.get()
        self.submit(
            "Finding similar tokens...",
            lambda: self.checkpoint.inspect(table, resolve()),
            lambda result: self.show(table, result)
        )

    def render_editor(self, text):
        self.vector.configure(state="normal")
        self.vector.delete("1.0", "end")
        self.vector.insert("1.0", text)
        self.vector.edit_reset()
        self.vector.edit_modified(False)

    def show(self, table, result):
        token_id, vector, self.neighbors, self.links, decoded = result
        editor_text = json.dumps(vector, allow_nan=False)
        self.selection = (table, token_id)
        label = self.checkpoint.labels.get(token_id, "") if isinstance(
            getattr(self.checkpoint, "labels", None), dict) else ""
        if not isinstance(label, str):
            label = str(label)
        self.title.configure(text=f"#{token_id}  {label[:30]}")
        special = " | Special token" if token_id in (
            getattr(self.checkpoint, "special_ids", None) or set()) else ""
        self.description.configure(text=f"{decoded!r} | {len(vector)} values{special}")
        self.render_editor(editor_text)
        self.draw()
        labels = getattr(self.checkpoint, "labels", None)
        label_count = len(labels) if isinstance(labels, dict) else 0
        self.status.configure(text=f"{label_count:,} tokens loaded  ·  {table.title()} weights for #{token_id}")

    def draw(self):
        self.canvas.delete("all")
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        cx, cy = w / 2, h / 2
        if self.selection is None:
            self.canvas.create_text(cx, cy, text="Search for a token to open its graph.", fill="#cbd5e1")
            return

        points = []
        for index, (score, token_id) in enumerate(self.neighbors):
            angle = 2 * math.pi * index / len(self.neighbors) - math.pi / 2
            x = cx + max(10, cx - 62) * math.cos(angle)
            y = cy + max(10, cy - 43) * math.sin(angle)
            width = 1 + 2 * score if isinstance(score, (int, float)) and math.isfinite(score) else 1
            self.canvas.create_line(cx, cy, x, y, fill="#64748b", width=width)
            points.append((x, y, score, token_id))
        for left, right in self.links:
            if (type(left) is int and type(right) is int
                    and 0 <= left < len(points) and 0 <= right < len(points)):
                self.canvas.create_line(*points[left][:2], *points[right][:2], fill="#334155")
        for x, y, score, token_id in points:
            self.node(x, y, token_id, score)
        self.node(cx, cy, self.selection[1], None)

    def node(self, x, y, token_id, score):
        labels = getattr(self.checkpoint, "labels", None)
        label = labels.get(token_id, f"#{token_id}") if isinstance(labels, dict) else f"#{token_id}"
        if not isinstance(label, str):
            label = str(label)
        label = label if len(label) <= 13 else label[:12] + "…"
        tag = f"token-{token_id}"
        color = "#fde68a" if score is None else "#7dd3fc"
        self.canvas.create_oval(x - 9, y - 9, x + 9, y + 9, fill=color, outline="", tags=tag)
        if score is None:
            caption = f"{label}  #{token_id}"
        elif isinstance(score, (int, float)) and math.isfinite(score):
            caption = f"{label}  {score:.2f}"
        else:
            caption = f"{label}  {score}"
        self.canvas.create_text(x, y + 21, text=caption, fill="#f1f5f9", tags=tag)
        if score is not None:
            self.canvas.tag_bind(tag, "<Button-1>", lambda _event: self.inspect(lambda: token_id))

    def apply(self):
        if self.selection is None:
            return

        def reject_constant(name):
            raise ValueError(f"Invalid JSON constant: {name}")

        try:
            vector = json.loads(self.vector.get("1.0", "end"), parse_constant=reject_constant)
        except ValueError as error:
            messagebox.showerror("Invalid JSON vector", str(error), parent=self.root)
            return
        if not isinstance(vector, list):
            messagebox.showerror(
                "Invalid JSON vector", "Expected a JSON array of numbers.", parent=self.root)
            return
        table, token_id = self.selection

        def applied(result):
            self.edited = True
            self.show(table, result)
            self.status.configure(text="Vector applied in memory. Save a checkpoint copy to keep it.")

        self.submit(
            "Applying vector and updating graph...",
            lambda: self.checkpoint.edit(table, token_id, vector),
            applied
        )

    def save(self):
        if self.vector.edit_modified():
            messagebox.showinfo("Unapplied vector", "Apply the vector before saving.", parent=self.root)
            return
        name = filedialog.asksaveasfilename(parent=self.root, title="Choose a new checkpoint folder")
        if name:
            destination = Path(name).expanduser().resolve()
            self.submit(
                "Saving checkpoint copy...",
                lambda: write_checkpoint(self.checkpoint.model, self.checkpoint.tokenizer, destination),
                lambda _: self.saved(destination)
            )

    def saved(self, destination):
        self.edited = False
        self.status.configure(text=f"Saved checkpoint to {destination}")

    def close(self):
        if self.pending is not None:
            return
        if not self.discard_draft():
            return
        if self.edited and not messagebox.askyesno(
            "Close checkpoint", "Close this editing session?", parent=self.root
        ):
            return
        self.worker.shutdown(wait=False)
        self.root.destroy()


def main(argv=None):
    """Open the token graph.

    By default this starts the browser workspace (the same server and UI as
    ``model-token-graph``) on 127.0.0.1, so the embedding graph, vocabulary
    browser, live token trace and layer stepper are one tool with one page key.
    Pass ``--tk`` for the original desktop window.
    """
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--tk", action="store_true", help="Use the original Tk desktop window")
    # everything else (the model and options such as --llama-url URL or --models-dir DIR)
    # goes to the workspace unchanged, so option values are never mistaken for the model
    args, rest = parser.parse_known_args(argv)
    if not args.tk:
        from .graph_workspace import main as workspace_main
        workspace_main(rest)
        return
    if len(rest) > 1 or (rest and rest[0].startswith("-")):
        parser.error("unrecognized arguments: " + " ".join(rest))
    args.model = rest[0] if rest else None
    if tk is None:
        raise SystemExit("This Python has no tkinter. Run without --tk to use the browser workspace.")
    root = tk.Tk()
    GraphWindow(root, args.model)
    root.mainloop()


if __name__ == "__main__":
    main()
