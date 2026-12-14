"""Figure S1: image-processing steps of the activity analysis, shown for one well.

Five panels (A-E), left to right, each with its own horizontal color bar:
    A  frame A (raw, grayscale)
    B  frame B (raw, grayscale), frame A + fps (default 5 frames = 1 s later)
    C  normalized difference |A - B| / (A + B)
    D  Gaussian-smoothed difference (11 x 11 kernel of activity_analysis.build_gaussian_kernel)
    E  smoothed difference above the noise threshold (binary mask)

The math is the same as activity_analysis.py: the difference is computed on the full-resolution frame
and cropped to the well afterwards, which equals the difference of the two cropped frames (pixel-wise
operation; the zero padding of an edge well gives A + B = 0 -> NaN -> 0 in both cases). Smoothing is
then done on the cropped difference, exactly as in activity_analysis._roi_activity.

Two ways to run (see FigS1_reproduce.txt):
    from the video   python generate_FigS1.py --video "<...>.avi" --roi "<..._roi_info.json>" --well D6
                     --export_frames data\\FigS1_frames
    from the frames  python generate_FigS1.py --frames data\\FigS1_frames
Only the two cropped raw frames are needed to redraw the figure; the other three panels are computed from them.
"""

import argparse
import csv
import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.signal import convolve2d

# activity_analysis.py / utils.py live in the repository root, demo_image_transformation.py in demo/.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "demo"))

from activity_analysis import _normalised_diff, build_gaussian_kernel  # noqa: E402

FRAME_A_NAME = "frame_A.png"
FRAME_B_NAME = "frame_B.png"
MANIFEST_NAME = "manifest.csv"
DIFF_VMAX = 1.0   # color bar range of the normalized difference (its full 0-1 range)
DIFF_WHITE = 0.9  # normalized difference at which the gray ramp reaches pure white
DIFF_CMAP = LinearSegmentedColormap.from_list("diff_gray", [(0, "black"), (DIFF_WHITE / DIFF_VMAX, "white"), (1, "white")])


def crop_frames_from_video(video, roi_path, well, frame_a, frame_b):
    """Return the two raw frames (float32 grayscale) cropped to the well, as in the pipeline."""
    from demo_image_transformation import _crop_square, _well_label_to_index
    from utils import load_roi, read_video_frame

    roi_data = load_roi(roi_path)
    roi = roi_data["roi"][_well_label_to_index(well, roi_data["num_row"], roi_data["num_col"])]
    xc, yc = (int(round(v)) for v in roi["center"][:2])
    radius = int(round(roi["radius"]))
    return [_crop_square(read_video_frame(video, idx), xc, yc, radius) for idx in (frame_a, frame_b)]


def export_frames(frames, out_dir, meta):
    """Write the cropped frames as lossless 8-bit grayscale PNGs plus manifest.csv."""
    os.makedirs(out_dir, exist_ok=True)
    for frame, name in zip(frames, (FRAME_A_NAME, FRAME_B_NAME)):
        rounded = np.clip(np.rint(frame), 0, 255)
        if np.abs(rounded - frame).max() > 0:
            print(f"[FigS1] note: {name} is not integer-valued; stored rounded to 8 bit")
        cv2.imwrite(os.path.join(out_dir, name), rounded.astype(np.uint8))
    with open(os.path.join(out_dir, MANIFEST_NAME), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["video", "well", "frame_a", "frame_b", "file_A", "file_B"])
        writer.writerow([meta["video"], meta["well"], meta["frame_a"], meta["frame_b"],
                         FRAME_A_NAME, FRAME_B_NAME])
    print(f"[FigS1] frames written to {out_dir}")


def load_frames(frames_dir):
    frames = []
    for name in (FRAME_A_NAME, FRAME_B_NAME):
        img = cv2.imread(os.path.join(frames_dir, name), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise SystemExit(f"[FigS1] cannot read {os.path.join(frames_dir, name)}")
        frames.append(img.astype(np.float32))
    return frames


def process(frame_a, frame_b, noise_threshold, gaussian_std):
    """Return the five panel images (A-E)."""
    diff = np.nan_to_num(_normalised_diff(frame_a.astype(np.float64), frame_b.astype(np.float64)), nan=0.0)
    smoothed = convolve2d(diff, build_gaussian_kernel(gaussian_std), mode="same", boundary="fill", fillvalue=0.0)
    binary = (smoothed > noise_threshold).astype(np.float64)
    return [frame_a, frame_b, diff, smoothed, binary]


def draw(panels, noise_threshold, size, fontsize, dpi, output, also_png):
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": fontsize,
        "svg.fonttype": "none",  # keep text live (Arial must be installed to view)
    })
    specs = [  # (image, vmin, vmax, cmap, color bar label, color bar ticks); no label = no color bar
        (panels[0], 0, 255, "gray", "Intensity", [0, 85, 170, 255]),
        (panels[1], 0, 255, "gray", None, None),
        (panels[2], 0, DIFF_VMAX, DIFF_CMAP, "Intensity change", [0, 0.2, 0.4, 0.6, 0.8, 1]),
        (panels[3], 0, float(panels[3].max()), "gray", None, None),
        (panels[4], 0, 1, "gray", None, None),
    ]

    width, height = size
    side, gap = 0.1, 0.12          # figure edge and panel gap (inches)
    top = 0.26                     # room above the panels for the letters
    cbar_gap, cbar_h = 0.17, 0.09  # panel -> color bar, color bar thickness
    n = len(specs)
    panel_w = (width - 2 * side - (n - 1) * gap) / n

    fig = plt.figure(figsize=(width, height))
    for i, (img, vmin, vmax, cmap, label, ticks) in enumerate(specs):
        x0 = side + i * (panel_w + gap)
        y0 = height - top - panel_w
        ax = fig.add_axes([x0 / width, y0 / height, panel_w / width, panel_w / height])
        ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.axis("off")
        fig.text(x0 / width, (height - top + 0.03) / height, "ABCDE"[i],
                 fontsize=fontsize + 4, fontweight="bold", ha="left", va="bottom")

        if label is None:
            continue
        cax = fig.add_axes([x0 / width, (y0 - cbar_gap - cbar_h) / height, panel_w / width, cbar_h / height])
        cbar = fig.colorbar(ScalarMappable(Normalize(vmin, vmax), cmap=cmap), cax=cax, orientation="horizontal")
        cbar.set_ticks(ticks)
        cbar.ax.tick_params(length=2, width=0.6, pad=1.5)
        cbar.outline.set_linewidth(0.6)
        cbar.set_label(label, labelpad=2)

    base = os.path.splitext(output)[0]
    fig.savefig(output, dpi=dpi)
    print(f"[FigS1] saved {output}")
    if also_png:
        fig.savefig(base + ".png", dpi=dpi)
        print(f"[FigS1] saved {base}.png")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    src = p.add_argument_group("source (use --frames, or --video with --roi and --well)")
    src.add_argument("--frames", help="Folder with frame_A.png / frame_B.png (from --export_frames); no video needed.")
    src.add_argument("--video", help="Source .avi (read-only).")
    src.add_argument("--roi", help="<video>_roi_info.json from the pipeline.")
    src.add_argument("--well", help="Well label, e.g. D6.")
    src.add_argument("--frame_a", type=int, default=0, help="Index of frame A.")
    src.add_argument("--frame_b", type=int, default=None, help="Index of frame B (default frame_a + fps).")
    src.add_argument("--fps", type=float, default=5.0, help="Used to pick frame B when --frame_b is not given.")
    src.add_argument("--export_frames", help="Write the cropped frames here (video mode) so the figure can be "
                                              "redrawn with --frames.")
    p.add_argument("--noise_threshold", type=float, default=0.6, help="Binarization threshold (pipeline default).")
    p.add_argument("--gaussian_std", type=float, default=0.9, help="Smoothing sigma (pipeline default).")
    p.add_argument("--size", type=float, nargs=2, default=[7.5, 2.2], metavar=("W", "H"), help="Page size, inches.")
    p.add_argument("--fontsize", type=float, default=8)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--also_png", action="store_true", help="Also write a PNG next to the SVG.")
    p.add_argument("--output", default="FigS1.svg")
    args = p.parse_args()

    if args.frames:
        frame_a, frame_b = load_frames(args.frames)
    elif args.video and args.roi and args.well:
        frame_b_idx = args.frame_b if args.frame_b is not None else args.frame_a + int(round(args.fps))
        frame_a, frame_b = crop_frames_from_video(args.video, args.roi, args.well, args.frame_a, frame_b_idx)
        if args.export_frames:
            export_frames([frame_a, frame_b], args.export_frames,
                          {"video": os.path.basename(args.video), "well": args.well.upper(),
                           "frame_a": args.frame_a, "frame_b": frame_b_idx})
    else:
        p.error("give --frames, or --video together with --roi and --well")

    panels = process(frame_a, frame_b, args.noise_threshold, args.gaussian_std)
    draw(panels, args.noise_threshold, args.size, args.fontsize, args.dpi, args.output, args.also_png)


if __name__ == "__main__":
    main()
