"""Draw the model-visualisation figures from models.json (real shapes and parameter counts
obtained by building the models with akida_models / convert_to_stateful)."""
import json, math, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "figs"))
D = json.load(open(os.path.join(HERE, "models.json")))

# ---- palette (reference categorical slots; text always in ink) -------------------------
INK, MUTED, GRID, SURF = "#191919", "#666666", "#e3e3e3", "#ffffff"
BLUE, ORANGE, AQUA, VIOLET, GREY = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#9c9c9c"
TINT = {BLUE: "#e4effc", ORANGE: "#fde9de", AQUA: "#d9f5ee", VIOLET: "#e8e3fa", GREY: "#efefef"}
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})


def shape(s):
    return [int(x) for x in re.findall(r"\d+", s)]


def parse(model):
    m = D[model]
    kern = {l[0]: l for l in m["kern"]}
    st = {l[0]: l for l in m["stateful"]}
    blocks = []
    names = [n for n in kern if re.fullmatch(r"ssm_layer_(\d+|head)", n)]
    for n in names:
        sub = kern.get(n + "/downsampling")
        out_k = shape((sub or kern[n])[2])           # (None, T, C) -> [T, C]
        kin = shape(kern[n][2])
        ip, rc, op = st[n + "_input_proj"], st[n], st[n + "_output_proj"]
        blocks.append(dict(
            name=n, ch=out_k[-1], T_after=out_k[-2] if len(out_k) > 2 else out_k[0],
            T_before=kin[-2], stride=kin[-2] // out_k[-2],
            s_in=shape(ip[2])[1], s_out=shape(op[2])[1],
            p_in=ip[3], p_rec=rc[3], p_out=op[3], bias=len(op[4]) == 2))
    return blocks


def box(ax, x, y, w, h, text, color, fs=9, bold=False, ink=INK, dashed=False, lw=1.4):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                       fc=TINT[color], ec=color, lw=lw, ls="--" if dashed else "-")
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=ink, fontweight="bold" if bold else "normal", linespacing=1.3)


def arrow(ax, x0, y0, x1, y1, color=MUTED, lw=1.3, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=11,
                                 color=color, lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}"))


def blank(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


# =========================================================================================
# Figure 1: the two forms of one network
# =========================================================================================
def fig_two_forms():
    W, H = 15, 8.0
    fig, ax = blank(W, H)
    ax.text(0.3, H - 0.35, "One network, two forms", fontsize=15, fontweight="bold", va="center")
    ax.text(0.3, H - 0.72, "Shown for tenn_recurrent_sc12. The UORED model has the same structure with 4 blocks.",
            fontsize=9.5, color=MUTED, va="center")

    def row(y, title, sub, kind):
        ax.text(0.3, y + 2.1, title, fontsize=11.5, fontweight="bold", va="center")
        ax.text(0.3 + len(title) * 0.115 + 0.2, y + 2.1, sub, fontsize=9.5, color=MUTED, va="center")
        x = 0.3
        if kind == "k":
            seq = [("Input\n(16384, 1)\nint16", GREY, 1.5), ("Rescaling\n÷ 2¹⁵", GREY, 1.3)]
        else:
            seq = [("Input chunk\n(256, 1)\nint16", GREY, 1.5), ("Rescaling\n÷ 2¹⁵", GREY, 1.3)]
        for t, c, w in seq:
            box(ax, x, y, w, 1.45, t, c, fs=8.8); arrow(ax, x + w, y + 0.72, x + w + 0.3, y + 0.72); x += w + 0.3
        # the repeated block
        bx, bw = x, 5.9
        ax.add_patch(FancyBboxPatch((bx, y - 0.25), bw, 1.95, boxstyle="round,pad=0,rounding_size=0.1",
                                    fc="none", ec=MUTED, lw=1, ls=(0, (4, 3))))
        ax.text(bx + bw - 0.1, y + 1.55, "× 6 blocks", fontsize=8.8, color=MUTED, ha="right", va="center")
        if kind == "k":
            parts = [("Kernelized\nSSM conv", ORANGE, 1.45), ("Stride\n(÷ 4 or 2)", GREY, 1.1),
                     ("Batch\nnorm", GREY, 0.95), ("ReLU", GREY, 0.75), ("Dropout", GREY, 0.95)]
        else:
            parts = [("Input\nprojection", BLUE, 1.15), ("Recurrent\nstate", ORANGE, 1.1),
                     ("Real\npart", GREY, 0.75), ("Output\nprojection ↓", BLUE, 1.25), ("ReLU", GREY, 0.7)]
        px = bx + 0.15
        for i, (t, c, w) in enumerate(parts):
            box(ax, px, y + 0.15, w, 1.15, t, c, fs=8.2)
            if i < len(parts) - 1:
                arrow(ax, px + w, y + 0.72, px + w + 0.1, y + 0.72, lw=1)
            px += w + 0.1
        x = bx + bw
        arrow(ax, x, y + 0.72, x + 0.3, y + 0.72); x += 0.3
        head = ("Head\n(Kernelized,\nno BN/ReLU)" if kind == "k" else "Head\n(same 4 steps,\nno BN/ReLU)")
        box(ax, x, y, 1.35, 1.45, head, VIOLET, fs=8.2); arrow(ax, x + 1.35, y + 0.72, x + 1.65, y + 0.72); x += 1.65
        out = ("Global avg\npool over\n64 steps" if kind == "k" else "1 output\nstep per chunk\n(12 logits)")
        box(ax, x, y, 1.45, 1.45, out, GREY if kind == "k" else AQUA, fs=8.2)
        if kind == "k":
            ax.text(x + 0.72, y - 0.4, "→ 1 prediction per 1 s window", fontsize=8.5, color=MUTED, ha="center")
        else:
            ax.text(x + 0.72, y - 0.4, "→ you average / smooth", fontsize=8.5, color=MUTED, ha="center")

    row(4.75, "Kernelized", "  trained on a GPU, sees a whole window at once", "k")
    row(0.75, "Stateful", "  runs on Pico, one chunk at a time, state carried over", "s")

    # conversion arrow in the middle
    ax.annotate("", xy=(3.2, 3.3), xytext=(3.2, 4.3),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.8, mutation_scale=16))
    ax.text(3.45, 3.95, "convert_to_stateful(model, 256)", fontsize=9.5, fontweight="bold", va="center")
    ax.text(3.45, 3.6, "A, B, C, log_dt  →  $\hat{A}$, $\hat{B}$, C   (zero-order hold)", fontsize=8.8, color=MUTED, va="center")

    # what changes list
    ax.text(8.6, 3.75, "Removed:  Stride, Dropout, global pooling\nFolded:  batch norm into the projection weights\nMoved:  the Stride's subsampling into the output projection", fontsize=8.8, color=MUTED, va="center", linespacing=1.6)
    ax.text(0.3, 0.25, "Legend:  orange = recurrent state-space layer   blue = projection (dense)   violet = classification head   grey = fixed-function / bookkeeping",
            fontsize=8.5, color=MUTED, va="center")
    fig.savefig(f"{OUT}/model_two_forms.png", dpi=170)
    plt.close(fig)


# =========================================================================================
# Figures 2/3: architecture of each zoo model
# =========================================================================================
def fig_arch(model, title, subtitle, in_label, fname, rate_label, win_label):
    B = parse(model)
    n = len(B)
    cw, gap = 1.45, 0.26
    nodes = n + 2   # input/rescale card + blocks + output card
    W = 0.4 + nodes * (cw + gap)
    H = 10.5
    fig, ax = blank(W, H)
    ax.text(0.3, H - 0.35, title, fontsize=15, fontweight="bold", va="center")
    ax.text(0.3, H - 0.75, subtitle, fontsize=9.5, color=MUTED, va="center")

    # ---------- card row (stateful view)
    y0, ch = 5.7, 3.2
    xs = [0.3 + i * (cw + gap) for i in range(nodes)]
    ax.text(0.3, y0 + ch + 0.45, "Pico (stateful) view: what runs for each 256-sample chunk", fontsize=10.5, fontweight="bold", va="center")
    box(ax, xs[0], y0, cw, ch, f"Input chunk\n(256, 1)\nint16\n\nRescaling\n÷ 2¹⁵\n→ [−1, 1)", GREY, fs=8.6)
    for i, b in enumerate(B):
        head = b["name"].endswith("head")
        c = VIOLET if head else BLUE
        label = "Head" if head else f"Block {i}"
        sub_txt = "logits, no BN/ReLU" if head else f"stride ÷{b['stride']}"
        x = xs[i + 1]
        ax.add_patch(FancyBboxPatch((x, y0), cw, ch, boxstyle="round,pad=0,rounding_size=0.08", fc="white", ec=c, lw=1.4))
        ax.text(x + cw / 2, y0 + ch - 0.3, label, fontsize=9.2, fontweight="bold", ha="center", va="center")
        ax.text(x + cw / 2, y0 + ch - 0.6, sub_txt, fontsize=8, color=MUTED, ha="center", va="center")
        cin = '1' if i == 0 else str(B[i - 1]['ch'])
        for j, (t, col) in enumerate([(f"Input proj\n{cin} → 64", BLUE), ("State\n64 complex", ORANGE), (f"Output proj\n64 → {b['ch']}", BLUE)]):
            box(ax, x + 0.12, y0 + ch - 1.57 - j * 0.72, cw - 0.24, 0.62, t, col, fs=7.9, lw=1.1)
    # arrows between cards
    for i in range(nodes - 1):
        arrow(ax, xs[i] + cw, y0 + ch / 2, xs[i + 1], y0 + ch / 2, lw=1.2)
    last = B[-1]
    box(ax, xs[-1], y0, cw, ch, f"Output\n(1, 1, {last['ch']})\n\none step\nper chunk\n\nlogits", AQUA, fs=8.6)
    # chunk-time labels under arrows
    ax.text(xs[0] + cw / 2, y0 - 0.28, "256 steps", fontsize=8.3, color=MUTED, ha="center")
    for i, b in enumerate(B):
        ax.text(xs[i + 1] + cw / 2, y0 - 0.28, f"→ {b['s_out']} step{'s' if b['s_out'] != 1 else ''} × {b['ch']} ch",
                fontsize=8.3, color=MUTED, ha="center")

    # ---------- tensor strip (kernelized view, to scale)
    ty0, th = 1.0, 3.3
    ax.text(0.3, ty0 + th + 0.45, "Tensor shape after each stage (training view): time shrinks, channels grow",
            fontsize=10.5, fontweight="bold", va="center")
    maxc = max(b["ch"] for b in B)
    stages = [("Input", 16384 if model == "sc12" else 8192, 1)] + [(f"Block {i}" if not b['name'].endswith('head') else "Head", b["T_after"], b["ch"]) for i, b in enumerate(B)]
    maxT = stages[0][1]
    for i, (nm, T, c) in enumerate(stages):
        cx = xs[i] + cw / 2
        wv = 0.25 + 1.15 * (math.log2(T) / math.log2(maxT))
        hv = 0.1 + (th - 0.35) * (c / maxc) ** 0.5
        col = GREY if i == 0 else (VIOLET if nm == "Head" else BLUE)
        ax.add_patch(Rectangle((cx - wv / 2, ty0 + 0.45), wv, hv, fc=TINT[col], ec=col, lw=1.3))
        ax.text(cx, ty0 + 0.45 + hv + 0.18, f"{T:,} × {c}", fontsize=8.5, ha="center", va="center")
        ax.text(cx, ty0 + 0.12, nm, fontsize=8.5, ha="center", va="center", color=MUTED)
    ax.text(xs[-1] + cw / 2, ty0 + 0.45 + 0.9, f"GAP over\n{stages[-1][1]} steps\n→ {last['ch']} logits", fontsize=8.5, ha="center", va="center", color=MUTED)
    ax.text(0.3, 0.45, "Rectangle width ∝ log₂(time steps); height ∝ √channels. Time steps are for the "
            f"{stages[0][1]:,}-sample training window.", fontsize=8.2, color=MUTED, ha="left", va="center")
    ax.text(0.3, 0.15, f"{rate_label}   ·   {win_label}", fontsize=8.8, color=MUTED, va="center")
    fig.savefig(f"{OUT}/{fname}", dpi=170)
    plt.close(fig)


# =========================================================================================
# Figure 4: inside one block
# =========================================================================================
def fig_block():
    W, H = 15, 7.6
    fig, ax = blank(W, H)
    ax.text(0.3, H - 0.35, "Inside one block: kernelized form and its stateful rewrite", fontsize=15, fontweight="bold", va="center")
    ax.text(0.3, H - 0.75, "Example: SC12 block 1 (8 → 16 channels, stride ÷4). Shapes are (time steps, channels) as built from akida_models.",
            fontsize=9.5, color=MUTED, va="center")

    # kernelized
    ax.text(0.3, 6.25, "Kernelized (training)", fontsize=11.5, fontweight="bold", va="center")
    ks = [("Input\n(4096, 8)", GREY, 1.55), ("Kernelized\nkernel from\nA, B, C, log_dt\n(4096, 16)", ORANGE, 2.35),
          ("Stride ÷ 4\n(1024, 16)", GREY, 1.7), ("BatchNorm\n(1024, 16)", GREY, 1.6), ("ReLU\n(1024, 16)", GREY, 1.4), ("Dropout\n(removed at\ndeployment)", GREY, 1.7)]
    x = 0.3
    for i, (t, c, w) in enumerate(ks):
        box(ax, x, 4.75, w, 1.25, t, c, fs=8.6)
        if i < len(ks) - 1:
            arrow(ax, x + w, 5.37, x + w + 0.3, 5.37)
        x += w + 0.3
    ax.text(0.3, 4.4, "The Kernelized layer builds a temporal kernel from A, B, C and log_dt, then convolves the whole window with it (FFT). "
            "It needs the full window, so memory grows with window length.", fontsize=8.8, color=MUTED, va="center")

    # arrow down
    arrow(ax, 7.5, 3.95, 7.5, 3.45, color=INK, lw=1.8)
    ax.text(7.75, 3.7, "convert_to_stateful", fontsize=9.5, fontweight="bold", va="center")

    # stateful
    ax.text(0.3, 3.2, "Stateful (deployment)", fontsize=11.5, fontweight="bold", va="center")
    ss = [("Input\n(64, 8)", GREY, 1.4, ""), ("Input projection\n$\hat{B}$   8 → 64\nno bias\n(64, 64)", BLUE, 1.9, "512 params"),
          ("StatefulRecurrent\ndiagonal $\hat{A}$\n64 complex states\n(64, 64, re/im)", ORANGE, 2.2, "128 params"),
          ("ExtractToken\nreal part\n(64, 64)", GREY, 1.5, ""), ("Output projection\nC   64 → 16\n+ bias (BN folded)\nstride ÷4 built in\n(16, 16)", BLUE, 2.35, "1,040 params"),
          ("ReLU\n(16, 16)", GREY, 1.1, "")]
    x = 0.3
    for i, (t, c, w, p) in enumerate(ss):
        box(ax, x, 1.45, w, 1.4, t, c, fs=8.4)
        if p:
            ax.text(x + w / 2, 1.2, p, fontsize=8.5, color=MUTED, ha="center", va="center")
        if i < len(ss) - 1:
            arrow(ax, x + w, 2.15, x + w + 0.22, 2.15)
        x += w + 0.22
    # state loop: from the right edge of the recurrent box, over the top, back to the left edge
    rx = 0.3 + 1.4 + 0.22 + 1.9 + 0.22
    ax.add_patch(FancyArrowPatch((rx + 2.2 - 0.3, 2.85), (rx + 0.3, 2.85), arrowstyle="-|>", mutation_scale=11,
                                 color=ORANGE, lw=1.6, connectionstyle="arc3,rad=0.55"))
    ax.text(rx + 1.1, 3.45, "state carried from the previous chunk", fontsize=8.5, color=ORANGE, ha="center", va="center")

    ax.text(0.3, 0.62, "Per step:   h[t] = $\hat{A}$ · h[t−1] + $\hat{B}$ · u[t]      y[t] = C · Re(h[t])      Only h (64 complex numbers per layer) persists between chunks.",
            fontsize=9.5, va="center", family="DejaVu Sans")
    ax.text(0.3, 0.22, "$\hat{A}$ and $\hat{B}$ come from the trained A, B and log_dt by zero-order-hold discretisation. The 64 states per layer are num_coeffs 32 × repeat 2.",
            fontsize=8.8, color=MUTED, va="center")
    fig.savefig(f"{OUT}/model_block_anatomy.png", dpi=170)
    plt.close(fig)


# =========================================================================================
# Figure 5: streaming
# =========================================================================================
def fig_stream():
    W, H = 15, 8.7
    fig, ax = blank(W, H)
    ax.text(0.3, H - 0.35, "Streaming: constant memory however long the stream runs", fontsize=15, fontweight="bold", va="center")
    ax.text(0.3, H - 0.75, "Illustrative signal. Chunk size 256 samples = product of all stride factors, so every chunk yields exactly one output step.",
            fontsize=9.5, color=MUTED, va="center")
    # waveform
    rng = np.random.default_rng(3)
    nchunk = 6
    cwid = 1.95
    x0 = 0.9
    t = np.linspace(0, nchunk, 1200)
    sig = 0.55 * np.sin(2 * np.pi * 3.3 * t) * (0.4 + 0.6 * np.exp(-((t - 3.0) ** 2) / 1.6)) + 0.12 * rng.standard_normal(t.size)
    ax.plot(x0 + t * cwid, 6.2 + sig * 0.85, color=MUTED, lw=0.9)
    ax.text(0.3, 6.2, "raw\nint16", fontsize=8.5, color=MUTED, va="center")
    for k in range(nchunk + 1):
        ax.plot([x0 + k * cwid] * 2, [5.35, 7.05], color=GRID, lw=1)
    for k in range(nchunk):
        ax.text(x0 + (k + 0.5) * cwid, 7.2, f"chunk {k}  (256 samples)", fontsize=8.5, ha="center", color=MUTED)
    # model boxes with state chain
    for k in range(nchunk):
        cx = x0 + (k + 0.5) * cwid
        arrow(ax, cx, 5.3, cx, 4.78)
        box(ax, cx - 0.78, 3.6, 1.56, 1.15, "Pico\nsame weights", BLUE, fs=8.8)
        arrow(ax, cx, 3.55, cx, 3.1)
        # logit bars
        v = np.array([0.2, 0.3, 0.25, 0.9 if 2 <= k <= 4 else 0.3, 0.15]) * (1 + 0.15 * rng.standard_normal(5))
        for j, val in enumerate(v):
            ax.add_patch(Rectangle((cx - 0.52 + j * 0.22, 2.2), 0.17, 0.8 * val, fc=TINT[AQUA], ec=AQUA, lw=1))
        ax.text(cx, 2.0, f"logits {k}", fontsize=8.3, ha="center", color=MUTED)
        if k < nchunk - 1:
            arrow(ax, cx + 0.78, 4.18, cx + cwid - 0.78, 4.18, color=ORANGE, lw=2)
            ax.text(cx + cwid / 2, 4.42, "state", fontsize=8.5, color=ORANGE, ha="center", fontweight="bold")
    # smoothing
    xe = x0 + nchunk * cwid
    ax.add_patch(FancyBboxPatch((x0, 0.55), nchunk * cwid, 0.85, boxstyle="round,pad=0,rounding_size=0.08", fc=TINT[GREY], ec=GREY, lw=1.3))
    ax.text(x0 + nchunk * cwid / 2, 0.97, "Your code: sliding mean over the last N logit vectors  →  softmax or sigmoid  →  trigger logic (threshold, hold time)",
            fontsize=9.3, ha="center", va="center")
    arrow(ax, x0 + nchunk * cwid / 2, 1.8, x0 + nchunk * cwid / 2, 1.45, lw=1.2)
    ax.text(xe + 0.05, 4.18, "…", fontsize=16, va="center", color=MUTED)
    ax.text(xe + 0.45, 6.2, "KWS: 16 ms\nper chunk (16 kHz)\nBearing: 6.1 ms\nper chunk (42 kHz)", fontsize=8.5, color=MUTED, va="center")
    ax.text(xe + 0.45, 4.0, "Memory: the 64\ncomplex states of\neach layer, not\nthe stream", fontsize=8.5, color=ORANGE, va="center")
    fig.savefig(f"{OUT}/model_streaming.png", dpi=170)
    plt.close(fig)


# =========================================================================================
# Figure 6: parameter budget
# =========================================================================================
def fig_params():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.3), gridspec_kw=dict(width_ratios=[7, 5.2]))
    fig.subplots_adjust(left=0.115, right=0.985, top=0.80, bottom=0.14, wspace=0.34)
    fig.text(0.015, 0.95, "Where the parameters live (stateful models)", fontsize=15, fontweight="bold", va="center")
    fig.text(0.015, 0.895, "Weights counted from the built Keras models. The projections hold almost everything; the recurrent layers add only 128 each.",
             fontsize=9.5, color=MUTED, va="center")
    cols = [("Input projection", BLUE, "p_in"), ("Recurrent state", ORANGE, "p_rec"), ("Output projection + bias", AQUA, "p_out")]
    for ax, (model, nm) in zip(axes, [("sc12", "SC12 keyword spotting"), ("uored", "UORED bearing fault")]):
        B = parse(model)
        labels = [("Head" if b["name"].endswith("head") else f"Block {i}") + f"  ({'1' if i == 0 else B[i-1]['ch']}→{b['ch']})" for i, b in enumerate(B)]
        y = np.arange(len(B))[::-1]
        left = np.zeros(len(B))
        for lab, c, key in cols:
            v = np.array([b[key] for b in B], float)
            ax.barh(y, v, left=left, color=c, height=0.62, edgecolor=SURF, linewidth=2, label=lab)
            left += v
        tot = left
        for yi, t_ in zip(y, tot):
            ax.text(t_ + tot.max() * 0.015, yi, f"{int(t_):,}", va="center", fontsize=8.8)
        ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8.8)
        ax.set_title(f"{nm}: {int(tot.sum()):,} params ≈ {tot.sum()/1024:.1f} KiB at int8", fontsize=10.5, loc="left", pad=8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_xlim(0, tot.max() * 1.14)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9.3, bbox_to_anchor=(0.5, -0.005))
    fig.savefig(f"{OUT}/model_param_budget.png", dpi=170)
    plt.close(fig)


# =========================================================================================
# Figure 7: how time shrinks
# =========================================================================================
def fig_time():
    fig, ax = plt.subplots(figsize=(11, 5.4))
    fig.subplots_adjust(left=0.085, right=0.86, top=0.82, bottom=0.14)
    fig.text(0.012, 0.95, "How a 256-sample chunk shrinks to one decision", fontsize=15, fontweight="bold", va="center")
    fig.text(0.012, 0.895, "Time steps left in each chunk after each block (stateful form). Strides multiply to 256, and no layer may subsample by more than 4.",
             fontsize=9.5, color=MUTED, va="center")
    for model, c, nm in [("sc12", BLUE, "SC12 (4·4·2·2·2·2)"), ("uored", ORANGE, "UORED (4·4·4·4)")]:
        B = [b for b in parse(model) if not b["name"].endswith("head")]
        steps = [256] + [b["s_out"] for b in B]
        xs = list(range(len(steps)))
        ax.plot(xs, steps, color=c, lw=2.2, marker="o", ms=7, mfc=SURF, mew=2, zorder=3)
        for i, b in enumerate(B):
            mid = (steps[i] * steps[i + 1]) ** 0.5
            if i < 2:      # both models share the first two segments
                if model == "sc12":
                    ax.text((xs[i] + xs[i + 1]) / 2 + 0.07, mid * 1.22, "÷4 (both models)", fontsize=8.8, color=INK, ha="left", fontweight="bold")
            else:
                f = 1.22 if model == "sc12" else 0.8
                ax.text((xs[i] + xs[i + 1]) / 2 + (0.06 if model == "sc12" else -0.06), mid * f, f"÷{b['stride']}", fontsize=8.8, color=c,
                        ha="left" if model == "sc12" else "right", fontweight="bold")
        ax.text(xs[-1] + 0.12, steps[-1] * (1.0 if model == "sc12" else 1.0), nm, color=c, fontsize=9.5, va="center", fontweight="bold")
        ax.text(xs[-1] + 0.12, steps[-1] * (0.62 if model == "sc12" else 0.62), "", fontsize=8)
    ax.set_yscale("log", base=2)
    ax.set_yticks([1, 2, 4, 8, 16, 32, 64, 128, 256]); ax.set_yticklabels(["1", "2", "4", "8", "16", "32", "64", "128", "256"])
    ax.minorticks_off()
    ax.set_xticks(range(7)); ax.set_xticklabels(["chunk in", "block 0", "block 1", "block 2", "block 3", "block 4", "block 5"])
    ax.set_ylabel("time steps per chunk (log scale)")
    ax.set_xlim(-0.2, 7.2)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.012, 0.03, "Both models end at 1 step per chunk. SC12 spends its last four blocks on ÷2; UORED uses ÷4 in all four of its blocks.", fontsize=8.8, color=MUTED)
    ax.set_ylim(0.5, 400)
    fig.savefig(f"{OUT}/model_time_reduction.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_two_forms()
    fig_arch("sc12", "tenn_recurrent_sc12: 12-class keyword spotting",
             "6 blocks + head, channels 8·16·32·64·96·128, 64 states per layer, 46,104 stateful weights",
             "", "model_sc12_architecture.png",
             "At 16 kHz one 256-sample chunk is 16 ms", "Trained on 16,384-sample (≈1 s) windows; scored by averaging 64 per-chunk logits")
    fig_arch("uored", "tenn_recurrent_uored: 4-label bearing fault classification",
             "4 blocks + head, channels 8·16·32·64, 64 states per layer, 16,440 stateful weights (current design)",
             "", "model_uored_architecture.png",
             "At 42 kHz one 256-sample chunk is about 6.1 ms", "Trained on 8,192-sample (≈195 ms) windows; scored per ≈1 s segment (164 chunks)")
    fig_block()
    fig_stream()
    fig_params()
    fig_time()
    print("ok")
