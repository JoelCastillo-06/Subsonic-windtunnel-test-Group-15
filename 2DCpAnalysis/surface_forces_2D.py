"""
AE2130-II Low-speed wind tunnel test - 3.2.3 Aerodynamic forces, 2D SD6060.

Lift, pressure drag, quarter-chord moment and centre of pressure from the
surface pressure taps, uncorrected for wind tunnel effects.

Put this file in the 2DCpAnalysis folder of the repo, next to:
    SLT_practical_coordinates.xlsx              exact x and y of every tap
    Organized_2D_Airfoil_Wind_Tunnel_Data.xlsx  measured pressures
and run:  python surface_forces_2D.py
Needs:    pip install numpy pandas matplotlib openpyxl

It writes 2D_surface_forces.xlsx and four figures to the same folder.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
COORDS_FILE = HERE / "SLT_practical_coordinates.xlsx"
DATA_FILE = HERE / "Organized_2D_Airfoil_Wind_Tunnel_Data.xlsx"
DATA_SHEET = "2Dairfoil_wide"

UPPER = [f"P{i:03d}" for i in range(1, 26)]    # leading edge -> trailing edge
LOWER = [f"P{i:03d}" for i in range(26, 50)]   # leading edge -> trailing edge
PT_COL = "P097"      # total pressure, same choice as the C_p script
CN_MIN = 0.1         # no centre of pressure below this |C_n|


def load_coordinates():
    """x/c and y/c of every tap (the file gives them in % of the chord)."""
    sheet = pd.read_excel(COORDS_FILE, header=None, usecols=[0, 1, 2])
    sheet.columns = ["tap", "x", "y"]
    sheet = sheet[sheet["tap"].isin(UPPER + LOWER)].set_index("tap")
    return sheet["x"].astype(float) / 100, sheet["y"].astype(float) / 100


def load_data():
    df = pd.read_excel(DATA_FILE, sheet_name=DATA_SHEET)
    df = df.dropna(subset=["Alpha"]).reset_index(drop=True)
    df["Run_nr"] = df["Run_nr"].astype(int)
    # Notes below the table make pandas read the columns as text.
    numeric = ["Alpha", "Delta_Pb", PT_COL] + UPPER + LOWER
    df[numeric] = df[numeric].astype(float)
    # The Excel sheet has 230.75 Pa here, the raw logger file has 228.30 Pa.
    df.loc[df["Run_nr"] == 8, "P001"] = 228.30
    return df


def pressure_coefficients(df):
    """C_p of all taps, one row per run."""
    dpb = df["Delta_Pb"]
    q = 0.211804 + 1.928442 * dpb + 1.879374e-4 * dpb**2   # tunnel calibration
    ps = df[PT_COL] - q                                    # static pressure
    cp = df[UPPER + LOWER].sub(ps, axis=0).div(q, axis=0)
    return cp, q


def integrate(cp, x, y, alpha_deg):
    """Integrate C_p around the airfoil with the trapezoidal rule."""
    # Closed contour: lower surface LE -> TE, then upper surface TE -> LE.
    contour = LOWER + UPPER[::-1] + LOWER[:1]
    c = cp[contour].to_numpy()
    xs, ys = x[contour].to_numpy(), y[contour].to_numpy()

    cp_mid = (c[:, 1:] + c[:, :-1]) / 2        # mean C_p on each panel
    dx, dy = np.diff(xs), np.diff(ys)
    xm, ym = (xs[1:] + xs[:-1]) / 2, (ys[1:] + ys[:-1]) / 2

    cn = cp_mid @ dx                           # perpendicular to the chord
    ca = -(cp_mid @ dy)                        # along the chord, towards the TE
    cm_le = -(cp_mid @ (xm * dx + ym * dy))    # about the LE, nose-up positive
    cm_c4 = cm_le + 0.25 * cn

    a = np.radians(np.asarray(alpha_deg))
    cl = cn * np.cos(a) - ca * np.sin(a)
    cdp = cn * np.sin(a) + ca * np.cos(a)

    xcp = np.full_like(cn, np.nan)
    ok = np.abs(cn) >= CN_MIN
    xcp[ok] = -cm_le[ok] / cn[ok]
    return pd.DataFrame({"C_l": cl, "C_m_c4": cm_c4, "C_d_pressure": cdp,
                         "C_n": cn, "C_a": ca, "x_cp_c": xcp})


def plot(res, column, label, name, ylim, alpha_min=-90):
    fig, ax = plt.subplots(figsize=(5, 3.8))
    styles = {"up": dict(color="#3b74b0", ls="-", marker="o", lw=1.2,
                         label=r"$\alpha$ increasing"),
              "down": dict(color="#c23b38", ls="--", marker="s", lw=1, mfc="white",
                           label=r"$\alpha$ decreasing")}
    for sweep, style in styles.items():
        part = res[(res["sweep"] == sweep) & (res["Alpha_deg"] >= alpha_min)]
        ax.plot(part["Alpha_deg"], part[column], ms=4, **style)
    if ylim[0] < 0 < ylim[1]:
        ax.axhline(0, color="k", lw=0.7)
    ax.set_xlabel(r"$\alpha$ (deg)")
    ax.set_ylabel(label)
    ax.set_xlim(-6, 15)
    ax.set_ylim(*ylim)
    ax.grid(ls=":", color="0.7")
    ax.legend(framealpha=1)
    fig.tight_layout()
    fig.savefig(HERE / name, dpi=300)
    plt.close(fig)


def main():
    x, y = load_coordinates()
    df = load_data()
    cp, q = pressure_coefficients(df)
    forces = integrate(cp, x, y, df["Alpha"])

    top = df["Alpha"].idxmax()
    res = pd.concat([pd.DataFrame({
        "Run_nr": df["Run_nr"], "Alpha_deg": df["Alpha"],
        "sweep": np.where(df.index <= top, "up", "down"),
        "q_inf_Pa": q}), forces], axis=1)
    res.to_excel(HERE / "2D_surface_forces.xlsx", index=False)

    plt.rcParams.update({"font.size": 11, "axes.labelsize": 12, "legend.fontsize": 10})
    plot(res, "C_l", r"$C_l$ (-)", "fig_cl_alpha.png", (-0.4, 1.2))
    plot(res, "C_d_pressure", r"$C_{d,p}$ (-)", "fig_cdp_alpha.png", (0, 0.2))
    plot(res, "C_m_c4", r"$C_{m,c/4}$ (-)", "fig_cm_alpha.png", (-0.08, 0))
    plot(res, "x_cp_c", r"$x_{cp}/c$ (-)", "fig_xcp_alpha.png", (0.2, 0.5), alpha_min=0)

    up = res[res["sweep"] == "up"]
    lin = up[up["Alpha_deg"].between(-4, 6)]
    slope, offset = np.polyfit(lin["Alpha_deg"], lin["C_l"], 1)
    best = up.loc[up["C_l"].idxmax()]
    print(f"Runs:             {len(res)}")
    print(f"Lift slope:       {slope:.4f} per deg (-4 to 6 deg)")
    print(f"Zero-lift angle:  {-offset / slope:.2f} deg")
    print(f"Maximum C_l:      {best['C_l']:.3f} at {best['Alpha_deg']:g} deg")
    print("Saved 2D_surface_forces.xlsx and four figures")


if __name__ == "__main__":
    main()
