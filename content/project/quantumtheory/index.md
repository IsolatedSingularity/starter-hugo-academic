---
title: "Quantum Trajectory Neural Networks"
summary: "Undergraduate research at Vanier College numerically solving quantum Hamilton–Jacobi equations and de Broglie–Bohm trajectories across quantum potentials using Crank–Nicolson PDE integration and recurrent neural networks."
date: 2019-09-01
external_link: ""
tags:
  - Quantum
  - Neural Networks
  - Numerical PDEs
  - Research
links:
  - name: GitHub
    url: https://github.com/IsolatedSingularity/Quantum-Trajectories/tree/main
    icon_pack: fab
    icon: github
image:
  filename: featured.jpg
  focal_point: Smart
url_pdf: "/project/quantumtheory/bohmian.pdf"
url_code: "https://github.com/IsolatedSingularity/Quantum-Trajectories/tree/main"
url_video: ""
---

## Overview

**Undergraduate Research — Vanier College (2018–2019)**
**Supervisor:** [Prof. Ivan Ivanov](https://euclid.vaniercollege.qc.ca/~iti/)
**Presented at:** Physics & AI Workshop (McGill University, May 2019)

Numerically integrated the time-dependent Schrödinger equation and associated de Broglie–Bohm guidance equations across potential barriers and harmonic wells, pairing unconditionally stable Crank–Nicolson evolution with recurrent neural networks (RNNs).

## Mathematical Formulation

Writing the wavefunction in polar form $\psi(x,t) = R(x,t)\,e^{i S(x,t)/\hbar}$, pilot-wave particle trajectories evolve under the guidance velocity

$$\dot{x}(t) = \frac{1}{m}\frac{\partial S}{\partial x}\Big|_{x(t)} = \frac{\hbar}{m}\,\mathrm{Im}\!\left(\frac{\nabla \psi}{\psi}\right),$$

reproducing quantum tunneling reflection/transmission splits directly from continuous trajectory ensembles.

- **Self-hosted Report:** [Download bohmian.pdf](/project/quantumtheory/bohmian.pdf)
