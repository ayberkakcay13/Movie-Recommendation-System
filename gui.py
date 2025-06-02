# gui.py

import ttkbootstrap as tb
from ttkbootstrap.constants import *
from tkinter import messagebox
import proje3 as engine  # hybrid, cf, cb, movies_merged, algo

class AutocompleteCombobox(tb.Combobox):
    def __init__(self, master=None, **kw):
        super().__init__(master, **kw)
        self._full_list = list(self['values'])
        self.bind('<KeyRelease>', self._on_keyrelease)

    def _on_keyrelease(self, event):
        pattern = self.get().lower()
        filtered = [w for w in self._full_list if pattern in w.lower()]
        self['values'] = filtered
        # artık otomatik açılma yok



class DarkRecommenderApp(tb.Window):
    def __init__(self):
        super().__init__(themename="darkly")
        self.title("🎥 Hybrid Movie Recommender")
        self.geometry("850x600")
        self._build_ui()

    def _build_ui(self):
        # --- Settings Frame ---
        frm = tb.Labelframe(self, text="Settings", padding=15)
        frm.pack(fill="x", padx=10, pady=5)

        # 1-3 sütunlarını eşit oranda genişlet
        for col in (1, 2, 3):
            frm.columnconfigure(col, weight=1)

        # --- User ID ---
        tb.Label(frm, text="User ID:").grid(row=0, column=0, sticky="w", padx=5, pady=5)
        self.user_entry = tb.Entry(frm)
        self.user_entry.grid(row=0, column=1, columnspan=3, sticky="ew", padx=5, pady=5)

        # --- Movie Title (Autocomplete) ---
        tb.Label(frm, text="Movie Title:").grid(row=1, column=0, sticky="w", padx=5, pady=5)
        titles = list(engine.movies_merged['title'])
        self.movie_combo = AutocompleteCombobox(frm, values=titles)
        self.movie_combo.grid(row=1, column=1, columnspan=3, sticky="ew", padx=5, pady=5)

        # --- Algorithm Selection ---
        tb.Label(frm, text="Algorithm:").grid(row=2, column=0, sticky="w", padx=5, pady=5)
        self.algo_var = tb.StringVar(value="hybrid")
        tb.Radiobutton(frm, text="Collaborative",   variable=self.algo_var, value="cf")    \
            .grid(row=2, column=1, padx=5, pady=5)
        tb.Radiobutton(frm, text="Content-based",   variable=self.algo_var, value="cb")    \
            .grid(row=2, column=2, padx=5, pady=5)
        tb.Radiobutton(frm, text="Hybrid",          variable=self.algo_var, value="hybrid")\
            .grid(row=2, column=3, padx=5, pady=5)

        # --- Top-N ---
        tb.Label(frm, text="Top-N:").grid(row=3, column=0, sticky="w", padx=5, pady=5)
        self.topn_spin = tb.Spinbox(frm, from_=1, to=20, width=5)
        self.topn_spin.set(5)
        self.topn_spin.grid(row=3, column=1, sticky="w", padx=5, pady=5)

        # --- Recommend Button + Status ---
        self.btn = tb.Button(frm, text="Recommend", bootstyle="success", command=self.on_recommend)
        self.btn.grid(row=4, column=1, columnspan=2, padx=5, pady=5)
        self.status = tb.Label(frm, text="", bootstyle="info")
        self.status.grid(row=4, column=3, sticky="w", padx=5, pady=5)

        # --- Results Frame ---
        res = tb.Labelframe(self, text="Recommendations", padding=10)
        res.pack(fill="both", expand=True, padx=10, pady=5)

        cols = ("Title", "Pred Rating")
        self.tree = tb.Treeview(res, columns=cols, show="headings", bootstyle="dark")
        self.tree.heading("Title", text="Title")
        self.tree.heading("Pred Rating", text="Pred Rating")
        self.tree.column("Title", width=550)
        self.tree.column("Pred Rating", width=100, anchor="center")

        vsb = tb.Scrollbar(res, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)

        self.tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

        # Zebra-striping
        self.tree.tag_configure('odd',  background='#2e2e2e')
        self.tree.tag_configure('even', background='#252525')


    def on_recommend(self):
        # input validation
        uid = self.user_entry.get().strip()
        if not uid.isdigit():
            return messagebox.showerror("Error", "Please enter a numeric User ID.")
        uid = int(uid)

        algo = self.algo_var.get()
        title = self.movie_combo.get().strip()
        topn  = int(self.topn_spin.get())

        mid = None
        if algo in ("cb","hybrid"):
            hits = engine.movies_merged[engine.movies_merged['title']==title]
            if hits.empty:
                return messagebox.showerror("Error", f"Movie not found: {title}")
            mid = hits['movieId'].iat[0]

        # disable + loading
        self.btn.state(['disabled'])
        self.status.config(text="Loading…")
        self.update_idletasks()

        # compute
        if algo=="cf":
            recs = engine.collaborative_filtering_recommender(uid, top_n=topn)
        elif algo=="cb":
            recs = engine.content_based_recommender(mid, top_n=topn)
        else:
            # hybrid default alpha=0.5
            recs = engine.hybrid_recommender(uid, movie_id=mid, top_n=topn, alpha=0.5)

        # fill treeview
        for r in self.tree.get_children():
            self.tree.delete(r)

        for i, m_id in enumerate(recs):
            tag = 'even' if i%2==0 else 'odd'
            t = engine.movies_merged.loc[engine.movies_merged['movieId']==m_id, 'title'].iat[0]
            p = engine.algo.predict(uid, m_id).est
            self.tree.insert("", "end", values=(t, f"{p:.2f}"), tags=(tag,))

        # restore
        self.status.config(text="Done.")
        self.btn.state(['!disabled'])


if __name__ == "__main__":
    app = DarkRecommenderApp()
    app.mainloop()
