"""Render the blog's equations as PNG images (matplotlib mathtext, no LaTeX install needed).

    python scripts/cs224w/render_equations.py --out docs/cs224w/figures/equations

Each equation is one transparent-free white PNG, tightly cropped, at 300 dpi. Add new equations to EQUATIONS.
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif"})

EQUATIONS = {
    "eq1_spl": r"$\mathrm{SPL} = \dfrac{1}{N}\sum_{i=1}^{N} S_i\,\dfrac{\ell_i}{\max(p_i,\ \ell_i)}$",
    "eq2_message_passing": r"$h_v^{(l+1)} = \mathrm{UPDATE}\left(h_v^{(l)},\ \mathrm{AGG}_{u \in \mathcal{N}(v)}\ "
                           r"\mathrm{MSG}\left(h_u^{(l)},\ h_v^{(l)},\ e_{uv}\right)\right)$",
    "eq3_gcn": r"$h_v' = \sum_{u \in \mathcal{N}(v)\,\cup\,\{v\}} \dfrac{1}{\sqrt{d_u\, d_v}}\, W h_u$",
    "eq4_sage": r"$h_v' = W_1 h_v + W_2 \cdot \mathrm{mean}_{u \in \mathcal{N}(v)}\ h_u$",
    "eq5_gatv2_alpha": r"$\alpha_{vu} = \mathrm{softmax}_{u \in \mathcal{N}(v)}\left(\mathbf{a}^{T}\,"
                       r"\mathrm{LeakyReLU}\left(W_s h_u + W_t h_v + W_e e_{uv}\right)\right)$",
    "eq6_gatv2_update": r"$h_v' = \sum_{u \in \mathcal{N}(v)} \alpha_{vu}\, W_s h_u$",
    "eq7_expert_cost": r"$\mathrm{cost}(g) = d_{\mathrm{graph}}(\mathrm{robot},\ g) + d_{\mathrm{geo}}(g,\ \mathrm{goal})$",
    "eq8_regret": r"$\mathrm{regret} = \mathrm{cost}(\hat{g}) - \min_{g \in C}\ \mathrm{cost}(g)$",
    "eq9_soft_targets": r"$p^{*}_g = \mathrm{softmax}_{g \in C}\left(-\dfrac{\mathrm{cost}(g)}{\tau}\right)$",
    "eq10_loss": r"$\mathcal{L} = -\sum_{g \in C} p^{*}_g\,\log p_\theta(g)$",
}


def render(tex: str, path: str, fontsize: int = 26, dpi: int = 300):
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=fontsize, color="#191919")
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="docs/cs224w/figures/equations")
    ap.add_argument("--only", nargs="*", help="names from EQUATIONS (default: all)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name, tex in EQUATIONS.items():
        if a.only and name not in a.only:
            continue
        render(tex, os.path.join(a.out, f"{name}.png"))
        print(name)


if __name__ == "__main__":
    main()
