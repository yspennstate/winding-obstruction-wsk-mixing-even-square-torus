# A winding obstruction to constant worst-start mixing of WSK dynamics on the even square torus

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Overview

Answering an open question of Wang, Yoshida, and Zhang (`arXiv:2607.10119`, Section 6), this paper proves that the worst-start total-variation mixing time of the Wang--Swendsen--Kotecký (WSK) cluster Markov chain for proper three-colourings of the even square torus $(\mathbb{Z}/N\mathbb{Z})^2$ is not uniformly bounded:

$$\liminf_{\substack{N \to \infty \\ N \text{ even}}} \frac{t_{\mathrm{mix}, N}(1/4)}{\log\log N} \ge \frac{1}{\log 2}.$$

The proof attaches a closed integer $1$-cochain to each Kempe component, proves that all nonzero component period vectors are primitive and mutually parallel, and combines the resulting conditional symmetric random-walk winding law with anti-concentration from a macroscopically tilted initial colouring.

## Repository contents

- `main.tex`, `main.pdf` — manuscript source and compiled PDF.
- `figures/` — vector PDF figures (`fig1_cochain_winding_torus.pdf`, `fig2_wsk_mixing_lower_bound.pdf`).
- `scripts/` — exact-arithmetic kernel and cochain verification scripts (`explore.py`, `audit.py`, `strip_audit.py`, `independent_audit.py`) and saved execution outputs.
- `SHA256SUMS`, `LICENSE` — integrity hashes and licenses (CC BY 4.0 for text/figures; MIT for scripts).
