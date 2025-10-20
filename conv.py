#!/usr/bin/env python3
import pandas as pd
import numpy as np

def compute_track_edges(df):
    x = df["x_m"].to_numpy()
    y = df["y_m"].to_numpy()
    wl = df["w_tr_left_m"].to_numpy()
    wr = df["w_tr_right_m"].to_numpy()

    # compute segment heading (atan2 of forward diff)
    dx = np.gradient(x)
    dy = np.gradient(y)
    headings = np.arctan2(dy, dx)

    # perpendicular (normal) vectors
    nx = -np.sin(headings)
    ny = np.cos(headings)

    # left/right boundary points
    x_left = x + nx * wl
    y_left = y + ny * wl
    x_right = x - nx * wr
    y_right = y - ny * wr

    # build combined dataframe
    df_left = pd.DataFrame({"x": x_left, "y": y_left, "type": "left"})
    df_right = pd.DataFrame({"x": x_right, "y": y_right, "type": "right"})
    return pd.concat([df_left, df_right], ignore_index=True)

def main():
    import argparse
    ap = argparse.ArgumentParser(description="Convert midline + widths to left/right boundary CSV")
    ap.add_argument("csv_in", help="Input CSV with x_m, y_m, w_tr_left_m, w_tr_right_m")
    ap.add_argument("csv_out", help="Output CSV (x,y,type)")
    args = ap.parse_args()

    df = pd.read_csv(args.csv_in, comment="#")
    out_df = compute_track_edges(df)
    out_df.to_csv(args.csv_out, index=False)
    print(f"✅ Wrote {len(out_df)} points to {args.csv_out}")

if __name__ == "__main__":
    main()
