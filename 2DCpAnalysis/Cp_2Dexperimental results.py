"""
AE2130-II Low-speed wind tunnel test - 3.2.1 Cp calc. from experimental data for 2D SD6060 for different AOA.

Also estimates transition (end of the laminar separation bubble: a sudden
pressure rise after a plateau) and turbulent separation (flat Cp in front of
the trailing edge) on the upper surface, shades them in the Cp panels and
plots their position against the angle of attack.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

COORDS_FILE = "SLT_practical_coordinates.xlsx"
DATA_FILE = "Organized_2D_Airfoil_Wind_Tunnel_Data.xlsx"
DATA_SHEET = "2Dairfoil_wide"
HERE = Path(__file__).resolve().parent

UPPER_TAPID = [f"P{i:03d}" for i in range(1, 26)]
LOWER_TAPID = [f"P{i:03d}" for i in range(26, 50)]
PT_COL = "P097"
DEFAULT_ANGLES = [-5, 0, 5, 10, 12.5, 14.1]

JUMP_MIN = 0.12
X_MIN = 0.35
FLAT_TOL = 0.05
TE_MIN = 0.08


def load_tap_positions(path):
    sheet = pd.read_excel(path, header=None, usecols=[0, 1])
    sheet.columns = ["tap", "x"]
    sheet = sheet[sheet["tap"].astype(str).str.match(r"^P\d{3}$")]
    x = dict(zip(sheet["tap"], pd.to_numeric(sheet["x"]) / 100.0))
    missing = [c for c in UPPER_TAPID + LOWER_TAPID if c not in x]
    if missing:
        sys.exit(f"Tap positions missing in {path}: {', '.join(missing)}")
    return (np.array([x[c] for c in UPPER_TAPID]), np.array([x[c] for c in LOWER_TAPID]))


def load_data(path):
    if Path(path).suffix == ".xlsx":
        df = pd.read_excel(path, sheet_name=DATA_SHEET)
        df = df.dropna(subset=["Alpha"]).reset_index(drop=True).copy()
        df["Run_nr"] = df["Run_nr"].astype(int)
        return df
    with open(path, encoding="utf-8-sig") as f:
        first, second = f.readline(), f.readline()
    if ";" in first:
        df = pd.read_csv(path, sep=";", decimal=",", encoding="utf-8-sig")
    else:
        skip = [1] if "Pa" in second else None
        df = pd.read_csv(path, sep=r"\s+", skiprows=skip)
    df = df.dropna(subset=["Alpha"]).reset_index(drop=True).copy()
    df["Run_nr"] = df["Run_nr"].astype(int)
    return df


def add_reference_pressures(df):
    df = df.copy()
    dpb = df["Delta_Pb"]
    df["q_inf"] = 0.211804 + 1.928442 * dpb + 1.879374e-4 * dpb**2
    df["ps_inf"] = df[PT_COL] - df["q_inf"]
    return df


def compute_cp(row):
    cp_u = (row[UPPER_TAPID].to_numpy(float) - row["ps_inf"]) / row["q_inf"]
    cp_l = (row[LOWER_TAPID].to_numpy(float) - row["ps_inf"]) / row["q_inf"]
    return cp_u, cp_l


def transition(x, m):
    best = None
    for j in range(1, len(m) - 1):
        if x[j] < X_MIN:
            continue
        jump = m[j] - m[j + 1]
        before = m[j - 1] - m[j]
        if jump > JUMP_MIN and before < 0.75 * jump:
            if best is None or jump > best[2]:
                best = (x[j], x[j + 1], jump)
    return best


def separation(x, m):
    if m[-1] < TE_MIN:
        return None
    s = len(m) - 1
    while s > 0 and abs(m[s - 1] - np.median(m[s:])) < FLAT_TOL:
        s -= 1
    return x[s] if len(m) - 1 - s >= 2 else None


def analyse(df):
    peaks = np.array([-compute_cp(df.loc[i])[0][:5].min() for i in df.index])
    i_max = int(np.argmax(peaks))
    top = df["Alpha"].idxmax()
    x = X_UPPER[:-1]
    rows = []
    for i in df.index:
        m = -compute_cp(df.loc[i])[0][:-1]
        stalled = i != i_max and df.at[i, "Alpha"] > df.at[i_max, "Alpha"] - 1 \
            and peaks[i] < 0.6 * peaks[i_max]
        sep = None if stalled or df.at[i, "Alpha"] <= 0 else separation(x, m)
        tr = None if stalled or sep is not None else transition(x, m)
        rows.append({
            "Run_nr": df.at[i, "Run_nr"],
            "Alpha_deg": df.at[i, "Alpha"],
            "sweep": "up" if i <= top else "down",
            "peak_minus_Cp": round(peaks[i], 2),
            "transition_xc_from": None if tr is None else round(tr[0], 3),
            "transition_xc_to": None if tr is None else round(tr[1], 3),
            "separation_xc": None if sep is None else round(sep, 3),
            "state": "stalled" if stalled else
                     ("trailing-edge separation" if sep is not None else "attached"),
        })
    return pd.DataFrame(rows, index=df.index)


def sweep_label(df, i):
    peak = df["Alpha"].idxmax()
    sweep = "increasing AoA" if i <= peak else "decreasing AoA"
    return f"run {df.at[i, 'Run_nr']}, {sweep}"


def ask_angles(df):
    measured = df["Alpha"].to_numpy()
    print(f"\nMeasured angles of attack: {measured.min():.1f}deg to "
          f"{measured.max():.1f}deg ({len(measured)} runs)")
    default = ", ".join(f"{a:g}" for a in DEFAULT_ANGLES)
    text = input("Type the angles of attack to plot, separated by commas "
                 f"[press Enter for default: {default}]: ").strip()
    if not text:
        text = default
        print(f"  Using default angles: {default}")

    rows = []
    for item in text.replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        try:
            wanted = float(item)
        except ValueError:
            print(f"  '{item}' is not a number, skipped.")
            continue

        nearest = measured[np.argmin(np.abs(measured - wanted))]
        if not np.isclose(nearest, wanted, atol=1e-6):
            print(f"  No data at AoA = {wanted:g}deg: using the nearest measured "
                  f"angle, AoA = {nearest:g}deg, instead.")
        matches = df.index[np.isclose(measured, nearest, atol=1e-6)].tolist()

        if len(matches) > 1:
            print(f"  AoA = {nearest:g}deg was measured {len(matches)} times:")
            for k, i in enumerate(matches, 1):
                print(f"    {k}) "
                      f"{sweep_label(df, i)}")
            choice = input("    Which one? Number, or 'a' for all "
                           "[default 1]: ").strip().lower()
            if choice == "a":
                pass
            elif choice.isdigit() and 1 <= int(choice) <= len(matches):
                matches = [matches[int(choice) - 1]]
            else:
                matches = matches[:1]
        for i in matches:
            if i not in rows:
                rows.append(i)
    return rows


def plot_cp(df, rows, out_png):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    colours = plt.cm.viridis(np.linspace(0, 0.9, len(rows)))
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]

    for k, i in enumerate(rows):
        row = df.loc[i]
        cp_u, cp_l = compute_cp(row)
        c, m = colours[k], markers[k % len(markers)]
        label = f"AoA = {row['Alpha']:g}°"
        if (df["Alpha"] == row["Alpha"]).sum() > 1:
            label += f" ({sweep_label(df, i)})"
        ax.plot(X_UPPER, -cp_u, "-", marker=m, color=c, ms=5, lw=1.4,
                label=f"{label}, upper")
        ax.plot(X_LOWER, -cp_l, "--", marker=m, color=c, ms=5, lw=1.4,
                mfc="white", label=f"{label}, lower")

    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel(r"$x/c$ (-)", fontsize=13)
    ax.set_ylabel(r"$-C_p$ (-)", fontsize=13)
    ax.set_xlim(0, 1)
    ax.tick_params(labelsize=11)
    ax.grid(True, ls=":", lw=0.6)
    ax.legend(fontsize=9, ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    print(f"\nFigure saved as {Path(out_png).name}")
    return fig


def plot_cp_panels(df, rows, out_png, feats=None):
    n = len(rows)
    ncols = 2 if n > 1 else 1
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.0 * nrows + 0.7),
                             sharex=True, sharey=True, squeeze=False)
    for k, i in enumerate(rows):
        ax = axes.flat[k]
        row = df.loc[i]
        cp_u, cp_l = compute_cp(row)
        ax.plot(X_UPPER, -cp_u, "-o", color="tab:blue", ms=5, lw=1.8,
                label="upper surface")
        ax.plot(X_LOWER, -cp_l, "--s", color="tab:red", ms=5, lw=1.8,
                mfc="white", label="lower surface")
        if feats is not None:
            r = feats.loc[i]
            if pd.notna(r["transition_xc_from"]):
                ax.axvspan(r["transition_xc_from"], r["transition_xc_to"],
                           color="tab:green", alpha=0.25, label="transition")
            if pd.notna(r["separation_xc"]):
                ax.axvspan(r["separation_xc"], 1, color="tab:orange", alpha=0.2,
                           label="separated")
        title = f"({chr(97 + k)}) α = {row['Alpha']:g}°"
        if feats is not None and feats.at[i, "state"] == "stalled":
            title += ", stalled"
        ax.set_title(title, fontsize=17)
        ax.axhline(0, color="k", lw=0.8)
        ax.grid(True, ls=":", lw=0.6)
        ax.set_xlim(0, 1)
        ax.tick_params(labelsize=15)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$-C_p$ (-)", fontsize=17)
    for ax in axes[-1, :]:
        ax.set_xlabel(r"$x/c$ (-)", fontsize=17)
    handles, labels = {}, {}
    for ax in axes.flat[:n]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(handles.values(), handles.keys(), loc="upper center",
               ncol=2, fontsize=15, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.75 / fig.get_figheight()))
    fig.savefig(out_png, dpi=300)
    print(f"\nFigure saved as {Path(out_png).name}")
    return fig


def plot_summary(res, out_png):
    up = res[res["sweep"] == "up"].sort_values("Alpha_deg")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    tr = up.dropna(subset=["transition_xc_from"])
    mid = (tr["transition_xc_from"] + tr["transition_xc_to"]) / 2
    ax.errorbar(tr["Alpha_deg"], mid,
                yerr=(tr["transition_xc_to"] - tr["transition_xc_from"]) / 2,
                fmt="o-", color="tab:blue", capsize=3, lw=1.4,
                label="transition (end of laminar separation bubble)")
    sp = up.dropna(subset=["separation_xc"])
    ax.plot(sp["Alpha_deg"], sp["separation_xc"], "s-", color="tab:red", lw=1.4, ms=5,
            label="turbulent separation onset")
    stall = up[up["state"] == "stalled"]["Alpha_deg"]
    if len(stall):
        before = up[up["Alpha_deg"] < stall.min()]["Alpha_deg"].max()
        ax.axvspan((before + stall.min()) / 2, up["Alpha_deg"].max() + 0.3,
                   color="0.85", label="stalled (suction peak collapsed)")
    ax.set_xlabel(r"$\alpha$ (deg)", fontsize=12)
    ax.set_ylabel(r"$x/c$ (-)", fontsize=12)
    ax.set_ylim(0, 1)
    ax.grid(True, ls=":", lw=0.6)
    ax.legend(fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    print(f"Figure saved as {Path(out_png).name}")


def save_all_cp(df, out_csv):
    top = df["Alpha"].idxmax()
    parts = []
    for i in df.index:
        row = df.loc[i]
        cp_u, cp_l = compute_cp(row)
        for side, taps, x, cp in (("upper", UPPER_TAPID, X_UPPER, cp_u),
                                  ("lower", LOWER_TAPID, X_LOWER, cp_l)):
            parts.append(pd.DataFrame({
                "Run_nr": row["Run_nr"], "Alpha_deg": row["Alpha"],
                "sweep": "up" if i <= top else "down",
                "surface": side, "tap": taps, "x_c": x,
                "p_Pa": row[taps].to_numpy(float),
                "q_inf_Pa": row["q_inf"], "ps_inf_Pa": row["ps_inf"], "Cp": cp}))
    pd.concat(parts).to_csv(out_csv, index=False, float_format="%.5f")
    print(f"Cp of all runs and taps saved as {Path(out_csv).name}")


def save_table(df, rows, out_csv):
    parts = []
    for i in rows:
        row = df.loc[i]
        cp_u, cp_l = compute_cp(row)
        for side, x, cp in (("upper", X_UPPER, cp_u), ("lower", X_LOWER, cp_l)):
            parts.append(pd.DataFrame({
                "Run_nr": row["Run_nr"], "Alpha_deg": row["Alpha"],
                "surface": side, "x_c": x, "Cp": cp}))
    pd.concat(parts).to_csv(out_csv, index=False, float_format="%.5f")
    print(f"Cp values saved as {Path(out_csv).name}")


def main():
    global X_UPPER, X_LOWER
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / DATA_FILE
    if not path.exists():
        found = [f for f in sorted(HERE.glob("*.csv")) + sorted(HERE.glob("*.txt"))
                 if not f.name.startswith("Cp_")
                 and "Alpha" in f.open(encoding="utf-8-sig", errors="ignore").readline()]
        if not found:
            sys.exit(f"No data file found in {HERE}")
        path = found[0]
    print(f"Data read from {path.name}")
    coords = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / COORDS_FILE
    if not coords.exists():
        sys.exit(f"Tap coordinates file not found: {coords}")
    X_UPPER, X_LOWER = load_tap_positions(coords)
    print(f"Tap positions read from {coords.name}")
    df = add_reference_pressures(load_data(path))

    print("\nReference pressures (first runs):")
    print(df[["Run_nr", "Alpha", "Delta_Pb", "q_inf", "ps_inf"]]
          .head().to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    save_all_cp(df, HERE / "2DCpData.csv")

    feats = analyse(df)
    feats.to_csv(HERE / "flow_features.csv", index=False)
    print("Transition/separation table saved as flow_features.csv")
    plot_summary(feats, HERE / "flow_features_vs_alpha.png")

    rows = ask_angles(df)
    if not rows:
        print("No angles selected.")
        return

    stem = path.stem
    layout = input("\nOne combined graph (c) or a separate panel per angle (s)? "
                   "[default s]: ").strip().lower()
    if layout == "c":
        plot_cp(df, rows, HERE / f"Cp_{stem}_combined.png")
    else:
        plot_cp_panels(df, rows, HERE / f"Cp_{stem}_panels.png", feats)
    save_table(df, rows, HERE / f"Cp_{stem}.csv")
    try:
        plt.show()
    except Exception:
        pass


if __name__ == "__main__":
    main()
