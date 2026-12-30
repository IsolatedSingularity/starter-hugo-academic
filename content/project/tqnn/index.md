---
title: "Topological Quantum Neural Networks"
summary: "Pip-installable Python toolkit developed with Fudan University researchers implementing TQFT-inspired spin-network encodings, gradient-free classification, real-time tensor-network simulation, automated CI testing, and interactive noise-robustness visualization."
date: 2024-06-01
external_link: ""
tags:
  - Work
  - Tensor Networks
  - Quantum Machine Learning
  - Python
links:
  - name: GitHub
    url: https://github.com/IsolatedSingularity/Topological-Quantum-Neural-Networks
    icon_pack: fab
    icon: github
image:
  focal_point: Smart
url_code: ""
url_video: ""
---

## Overview

Developed in collaboration with [Prof. Antonino Marcianò](https://phys.fudan.edu.cn/f7/88/c7605a63368/page.htm) (Fudan University) and [Prof. Emanuele Zappala](https://eazappala.com/), **TQNN** is a packaged Python toolkit exploring topological quantum field theory (TQFT) and spin-network representations as noise-resilient quantum machine learning models.

## Architecture & Engineering

- **Spin-Network Encoding:** Maps structured classical and quantum data onto hexagonal/lattice spin-network states labeled by $\mathrm{SU}(2)$ representation weights $j_i = N + \lfloor x_i \rfloor$, evaluating transition amplitudes via tensor contractions.
- **Gradient-Free Classification & Noise Studies:** Benchmarks classification generalization under progressive depolarization and amplitude-damping noise channels, comparing topological encodings against standard parameterized circuits.
- **Software Packaging:** Shipped as a pip-installable package with CLI entry points, automated `pytest` suites, CI workflows, and three interactive GUI/visualization tools for inspecting lattice state evolution in real time.
