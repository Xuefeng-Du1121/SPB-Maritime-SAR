"""Result figures of the SPB manuscript, read directly from the result files (no number typed by hand).
Run with the spb-gate0 venv (matplotlib): python scripts/figs_spb.py -> results/figures/*.pdf, *.png"""
import csv, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SAR = Path("/home/ubuntu-a/data/spb-sar/results")
G0 = Path("/home/ubuntu-a/data/spb-gate0/results")
OUT = SAR / "figures"
OUT.mkdir(exist_ok=True)
J = lambda p: json.loads(Path(p).read_text())

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#52514e", "axes.linewidth": 0.6,
    "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.labelcolor": "#0b0b0b",
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e1e0d9", "grid.linewidth": 0.5,
    "lines.linewidth": 1.4, "lines.markersize": 4.5, "savefig.dpi": 300, "pdf.fonttype": 42,
})
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
# belief identity: B4 (method) orange, B3 blue, B2 aqua (first three reference slots); baselines in grey, oracle black
COL = {"B0": "#b5b3ab", "B1": "#6f6d67", "B2": "#1baf7a", "B3": "#2a78d6", "B4": "#eb6834", "B5": INK,
       "B6": "#b5b3ab", "B7": "#b5b3ab", "B3-noclass": "#2a78d6", "B4-noclass": "#eb6834"}
MRK = {"B0": "v", "B1": "s", "B2": "D", "B3": "^", "B4": "o", "B5": "*", "B6": "<", "B7": ">",
       "B3-noclass": "^", "B4-noclass": "o"}
NAME = {"B0": "B0 fixed", "B1": "B1 inflated", "B2": "B2 independent", "B3": "B3 shared",
        "B4": "B4 hierarchical", "B5": "B5 oracle", "B6": "B6 reseed", "B7": "B7 ensemble"}
W = 6.6  # inches, cas-sc text width


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("wrote", name)


def tag(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=9, ha="right", va="bottom")


def errbar(ax, x, d, **kw):
    lo, hi = d["ci"]
    ax.errorbar(x, d["mean"], yerr=[[d["mean"] - lo], [hi - d["mean"]]], capsize=2, elinewidth=0.9, **kw)


def hollow(b):
    return dict(mfc="white" if b.endswith("noclass") else COL[b], mec=COL[b])


# ---------------------------------------------------------------- fig_kappa: shared share of the forecast error
def fig_kappa():
    def rows(p):
        return [r for r in csv.DictReader(open(p)) if r["variant"] == "main" and r["G"] == "3" and r["rbin"] == "r<=2"]
    kc = J(G0 / "kappa_laser_v1/kappa_by_composition.json")
    D = [2, 6, 12, 24]
    ser = [("GLAD (drogued)", INK, "o", [(float(r["kappa"]), float(r["ci_lo"]), float(r["ci_hi"]), float(r["I_km2"]), float(r["S_km2"]))
                                        for r in sorted(rows(G0 / "gate0_v1/kappa_table.csv"), key=lambda r: int(r["D"]))])]
    for c, col, m in (("drogued", "#2a78d6", "s"), ("undrogued", "#1baf7a", "D"), ("mixed", "#eb6834", "^")):
        ser.append((f"LASER {c}", col, m, [(kc[f"{c}-D{d}"]["kappa"], *kc[f"{c}-D{d}"]["ci"], kc[f"{c}-D{d}"]["I_km2"],
                                            kc[f"{c}-D{d}"]["S_km2"]) for d in D]))
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.2))
    for i, (lab, col, m, v) in enumerate(ser):
        v = np.array(v); x = np.array(D) * (1 + 0.04 * (i - 1.5))
        ax[0].errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=col, marker=m, capsize=2, elinewidth=0.8,
                       mfc="white" if i == 0 else col, label=lab)
        ax[1].plot(x, v[:, 3], color=col, marker=m, mfc="white" if i == 0 else col, label=lab)
        ax[1].plot(x, v[:, 4], color=col, marker=m, ls=":", lw=0.9, mfc="white" if i == 0 else col)
    for a in ax:
        a.set_xscale("log"); a.set_xticks(D); a.set_xticklabels([str(d) for d in D]); a.minorticks_off()
        a.set_xlabel(r"search delay $\Delta_d$ (h)")
    ax[0].set_ylabel(r"$\kappa_{\mathrm{drift}}=S/(S+I)$"); ax[0].set_ylim(0.6, 1.01)
    ax[0].legend(frameon=False, loc="lower left", ncol=2)
    ax[1].set_yscale("log"); ax[1].set_ylabel(r"variance (km$^2$)")
    from matplotlib.lines import Line2D
    ax[1].legend([Line2D([], [], color=INK2, ls=":", lw=0.9), Line2D([], [], color=INK2)],
                 ["shared $S$", "individual $I$"], frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    tag(ax[0], "a"); tag(ax[1], "b")
    fig.tight_layout(); save(fig, "fig_kappa")


# ---------------------------------------------------------------- fig_main: H1 on LASER, planners, cross-basin
def fig_main():
    e1, ood = J(SAR / "e1/summary.json"), J(SAR / "eood/summary.json")
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.4), gridspec_kw=dict(width_ratios=[1.0, 1.35, 1.0]))
    bel = ["B0", "B1", "B2", "B3", "B4", "B5"]
    for a, src, title in ((ax[0], {b: e1["cells"][f"anchor|{b}"] for b in bel}, "LASER (test), $G=3$"),
                          (ax[2], ood["pooled"]["means"], "Kuroshio (GDP), $G=2$")):
        for i, b in enumerate(bel):
            a.bar(i, src[b]["success_rate"], width=0.62, color=COL[b], edgecolor="white", linewidth=0.8)
            a.text(i, src[b]["success_rate"] + 0.015, f"{src[b]['success_rate']:.2f}", ha="center", fontsize=6.5, color=INK2)
        a.set_xticks(range(len(bel))); a.set_xticklabels(bel); a.set_ylim(0, 1.05); a.set_ylabel("success rate")
        a.set_title(title, loc="left", color=INK2)
    h1, pr = e1["H1"], ood["primary"]
    ax[0].text(0.02, 0.97, f"B4$-$B1 = {h1['mean']:+.3f}\n95% CI [{h1['ci'][0]:.3f}, {h1['ci'][1]:.3f}]",
               transform=ax[0].transAxes, va="top", fontsize=6.5)
    ax[2].text(0.02, 0.97, f"B4$-$B1 = {pr['mean']:+.3f}\n95% CI [{pr['ci'][0]:.3f}, {pr['ci'][1]:.3f}]",
               transform=ax[2].transAxes, va="top", fontsize=6.5)
    planners = [("anchor", "anchor"), ("pvf-greedy", "PVF-greedy"), ("aco-search", "ACO"), ("sector-search", "sector"),
                ("sector-search-reloc", "sector + reloc."), ("expanding-square", "exp. square"),
                ("expanding-square-reloc", "exp. sq. + reloc.")]
    a = ax[1]
    for j, (p, lab) in enumerate(planners):
        v = {b: e1["cells"][f"{p}|{b}"]["success_rate"] for b in ("B0", "B1", "B4")}
        a.plot([v["B1"], v["B4"]], [j, j], color="#e1e0d9", lw=2.2, zorder=1)
        for b in ("B0", "B1", "B4"):
            a.plot(v[b], j, marker=MRK[b], color=COL[b], ls="", zorder=3, label=NAME[b] if j == 0 else None)
    a.set_yticks(range(len(planners))); a.set_yticklabels([l for _, l in planners]); a.invert_yaxis()
    a.set_xlabel("success rate (LASER)"); a.grid(axis="x"); a.grid(axis="y", visible=False); a.set_xlim(0, 1.0)
    a.legend(frameon=False, loc="lower right", fontsize=6.5, handletextpad=0.2)
    a.set_title("same beliefs, other planners", loc="left", color=INK2)
    for a, t in zip(ax, "abc"):
        tag(a, t)
    fig.tight_layout(); save(fig, "fig_main")


# ---------------------------------------------------------------- fig_mech: H2 (sharing), H3 (delay), E3-R (real forecast)
def fig_mech():
    e = J(SAR / "e2e3/summary.json"); r = J(SAR / "e3r/summary.json")
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.3))
    a = ax[0]; Gs = [1, 2, 3, 4, 6]
    for b in ("B2", "B3", "B4"):
        a.plot(Gs, [e["cells"][f"e2-G{g}-d12"][b]["success_rate"] for g in Gs], color=COL[b], marker=MRK[b], label=NAME[b])
    a.set_xticks(Gs); a.set_xlabel("survivors $G$"); a.set_ylabel("success rate"); a.set_ylim(0.6, 0.97)
    a.legend(frameon=False, loc="lower right")
    a.set_title("Tier S, $\\Delta_d=12$ h", loc="left", color=INK2)
    a = ax[1]; D = [2, 6, 12, 24]
    for b in ("B0", "B4", "B5"):
        a.plot(D, [e["cells"][f"e3-d{d}"][b]["success_rate"] for d in D], color=COL[b], marker=MRK[b], label=NAME[b],
               ls="--" if b == "B5" else "-")
    a.set_xscale("log"); a.set_xticks(D); a.set_xticklabels([str(d) for d in D]); a.minorticks_off()
    a.set_xlabel(r"search delay $\Delta_d$ (h)"); a.set_ylim(0, 1.05); a.legend(frameon=False, loc="lower left")
    a.set_title("Tier S, $G=3$", loc="left", color=INK2)
    a = ax[2]; F = [("an", "analysis"), ("L0", "$L=0$"), ("L1", "$L=1$ d"), ("L2", "$L=2$ d")]
    for k, (ds, col, m, dx) in enumerate((("laser", "#2a78d6", "o", -0.12), ("glad", "#1baf7a", "s", 0.12))):
        for j, (f, _) in enumerate(F):
            errbar(a, j + dx, r["cells"][f"{ds}|{f}"]["contrasts"]["B4-B1"], color=col, marker=m, ls="",
                   label=("LASER" if ds == "laser" else "GLAD") if j == 0 else None)
    a.axhline(0, color=MUTED, lw=0.6)
    a.set_xticks(range(len(F))); a.set_xticklabels([l for _, l in F]); a.set_xlabel("forecast the beliefs see")
    a.set_ylabel("B4 $-$ B1 success"); a.set_ylim(-0.02, 0.42)
    a.legend(frameon=False, loc="upper center", ncol=2)
    a.set_title("Tier R, persistence forecast", loc="left", color=INK2)
    for a, t in zip(ax, "abc"):
        tag(a, t)
    fig.tight_layout(); save(fig, "fig_mech")


# ---------------------------------------------------------------- fig_h4: predicted vs observed transfer
def fig_h4():
    e = J(SAR / "e4/summary.json"); t = J(SAR / "e4/tier_r.json")
    fig, a = plt.subplots(figsize=(3.2, 2.8))
    a.plot([0, 1], [0, 1], color=MUTED, lw=0.7, ls="--")
    a.text(0.72, 0.66, "observed = predicted", rotation=40, color=MUTED, fontsize=6.5, ha="center", va="top")
    for b, key in (("B3", "B3"), ("B4", "H4")):  # the B4 fit is stored as the registered H4 result
        c = e[key]["cells"]; x = np.array([v["rho_hat"] for v in c.values()]); y = np.array([v["reduction"] for v in c.values()])
        a.plot(x, y, marker=MRK[b], color=COL[b], ls="", label=f"{NAME[b]}, Tier S")
        xx = np.linspace(0.05, 1, 20)
        a.plot(xx, e[key]["intercept"] + e[key]["slope"] * xx, color=COL[b], lw=0.8)
    for k, p in t["points"].items():
        a.plot(p["rho_hat"], p["reduction"], marker="o", mfc="white", mec=INK, ls="", ms=4,
               label="B4, Tier R" if k == next(iter(t["points"])) else None)
    h = e["H4"]
    a.text(0.03, 0.97, f"B4 slope {h['slope']:.3f}, 90% CI [{h['ci90'][0]:.3f}, {h['ci90'][1]:.3f}]",
           transform=a.transAxes, va="top", fontsize=6.5)
    a.set_xlabel(r"predicted reduction $\hat\rho$ (Prop. 1)"); a.set_ylabel("observed squared-error reduction")
    a.set_xlim(0, 1.02); a.set_ylim(0, 1.02); a.legend(frameon=False, loc="lower right")
    fig.tight_layout(); save(fig, "fig_h4")


# ---------------------------------------------------------------- fig_e5: heterogeneous survivors
def fig_e5():
    e = J(SAR / "e568/summary.json")["cells"]
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.3))
    S = [("e5s-homog", "same class"), ("e5s-known-0.02", "known $\\Delta\\lambda$=0.02"),
         ("e5s-unknown-0.02", "unknown 0.02"), ("e5s-unknown-0.04", "unknown 0.04")]
    L = [("e5l-drogued", "drogued"), ("e5l-undrogued", "undrogued"), ("e5l-mixed", "mixed")]
    for a, cells, bel, title in ((ax[0], S, ("B0", "B2", "B3", "B4"), "Tier S, third survivor of another class"),
                                 (ax[1], L, ("B1", "B3-noclass", "B3", "B4-noclass", "B4"), "LASER clusters by composition")):
        n = len(bel)
        for j, (c, _) in enumerate(cells):
            for i, b in enumerate(bel):
                a.plot(j + (i - (n - 1) / 2) * 0.14, e[c][b]["success_rate"], marker=MRK[b], ls="", ms=5, **hollow(b),
                       label=(NAME.get(b, b.replace("-noclass", " w/o class offset"))) if j == 0 else None)
        a.set_xticks(range(len(cells))); a.set_xticklabels([l for _, l in cells]); a.set_ylabel("success rate")
        a.set_title(title, loc="left", color=INK2); a.set_xlim(-0.5, len(cells) - 0.5)
    ax[0].legend(frameon=False, loc="lower left", fontsize=6.5, ncol=2); ax[0].set_ylim(0.3, 1.0)
    ax[1].legend(frameon=False, loc="lower left", fontsize=6.5, ncol=2); ax[1].set_ylim(0.05, 0.9)
    for a, t in zip(ax, "ab"):
        tag(a, t)
    fig.tight_layout(); save(fig, "fig_e5")


# ---------------------------------------------------------------- fig_budget: particle budget (E6) and robustness (E8)
def fig_budget():
    E = J(SAR / "e568/summary.json"); e = E["cells"]; c = E["contrasts"]
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.4), gridspec_kw=dict(width_ratios=[1.0, 1.2]))
    a = ax[0]; Ms = [16, 32, 64, 128]; Ns = [16, 32, 64, 128]
    Z = np.array([[e[f"e6-B4-M{m}-N{n}"]["B4"]["success_rate"] for n in Ns] for m in Ms])
    im = a.imshow(Z, cmap="Blues", vmin=0.5, vmax=1.0, origin="lower")
    for i in range(4):
        for j in range(4):
            a.text(j, i, f"{Z[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if Z[i, j] > 0.8 else INK)
    a.set_xticks(range(4)); a.set_xticklabels(Ns); a.set_yticks(range(4)); a.set_yticklabels(Ms); a.grid(False)
    a.set_xlabel("inner particles per target $N$"); a.set_ylabel("outer members $M$")
    a.set_title("B4 success rate, Tier S", loc="left", color=INK2)  # the B0 budget sweep is quoted in the text
    a = ax[1]
    C = [("e8-noid", "no identity"), ("e8-pd0.6", "$p_d=0.6$"), ("e8-drop0.5", "50% detections lost"), ("e8-lkp3km", "LKP error 3 km")]
    for j, (k, _) in enumerate(C):
        for b, dx in (("B3", -0.12), ("B4", 0.12)):
            errbar(a, j + dx, c[k][f"{b}-B1"], color=COL[b], marker=MRK[b], ls="", label=f"{b} $-$ B1" if j == 0 else None)
    h1 = J(SAR / "e1/summary.json")["H1"]
    a.axhspan(h1["ci"][0], h1["ci"][1], color="#fbe1d6", lw=0, zorder=0)
    from matplotlib.patches import Patch
    a.axhline(0, color=MUTED, lw=0.6)
    a.set_xticks(range(len(C))); a.set_xticklabels([l for _, l in C], fontsize=6.5); a.set_ylabel("difference in success")
    hd, lb = a.get_legend_handles_labels()
    a.legend(hd + [Patch(color="#fbe1d6", lw=0)], lb + ["H1 interval (nominal)"], frameon=False, loc="lower left")
    a.set_title("LASER, perturbed conditions", loc="left", color=INK2)
    for a, t in zip(ax, "ab"):
        tag(a, t)
    fig.tight_layout(); save(fig, "fig_budget")


# ---------------------------------------------------------------- fig_e7: learned residual vs anchor
def fig_e7():
    e = J(SAR / "e7/summary.json")
    fig, a = plt.subplots(figsize=(3.4, 2.4))
    for j, (k, v) in enumerate(e.items()):
        b = k.split("eval ")[-1]
        a.plot(j, v["anchor"], marker="_", ms=12, mew=1.5, color=MUTED, ls="", label="anchor alone" if j == 0 else None)
        a.errorbar(j, v["residual"], yerr=v["seed_sd"], marker=MRK[b], color=COL[b], capsize=2, ls="")
    a.set_xticks(range(len(e))); a.set_xticklabels([k.replace(" / ", "\n") for k in e], fontsize=6)
    a.set_ylabel("success rate (residual policy)"); a.legend(frameon=False, loc="upper left")
    fig.tight_layout(); save(fig, "fig_e7")


if __name__ == "__main__":
    for f in (fig_kappa, fig_main, fig_mech, fig_h4, fig_e5, fig_budget, fig_e7):
        f()
