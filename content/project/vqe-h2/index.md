---
title: "H₂ Variational Quantum Eigensolver (VQE)"
summary: "End-to-end molecular hydrogen VQE pipeline built for the UBC / Institut Quantique Quantum Chemistry Workshop (2nd-place finalist), spanning Jordan–Wigner fermion-to-qubit mapping, Pauli Hamiltonians, parameterized ansatz circuits, exact-diagonalization validation, and CLI visualization."
date: 2025-05-01
external_link: ""
tags:
  - Quantum Chemistry
  - VQE
  - Python
  - Research
links:
  - name: GitHub
    url: https://github.com/IsolatedSingularity/Quantum-Chemistry-Eigensolver
    icon_pack: fab
    icon: github
  - name: Workshop Presentation
    url: https://drive.google.com/file/d/1Bnv3afz3bQd2RWGMXpu5uxN10CPC2vnw/view?usp=sharing
    icon_pack: fas
    icon: desktop
image:
  filename: featured.jpg
  focal_point: Smart
url_pdf: ""
url_code: "https://github.com/IsolatedSingularity/Quantum-Chemistry-Eigensolver"
url_video: ""
---

## Overview

**Quantum Chemistry Workshop — UBC / [Institut Quantique](https://www.usherbrooke.ca/iq/fr) (May 2025)**
**Distinction:** 2nd-Place Finalist for Visualization and Presentation

Implemented a clean, modular Python Variational Quantum Eigensolver (VQE) toolkit from scratch to compute the full molecular dissociation curve $E(R)$ of $\mathrm{H}_2$ in the minimal STO-3G basis, validated point-by-point against exact diagonalization.

## Technical Implementation

- **Fermion-to-Qubit Mapping:** Constructed the second-quantized $\mathrm{H}_2$ electronic Hamiltonian and mapped creation/annihilation operators onto Pauli strings via the Jordan–Wigner transformation.
- **Variational Optimization & Validation:** Parameterized hardware-efficient and chemistry-inspired ansatz circuits minimizing the Rayleigh–Ritz upper bound

$$E(\boldsymbol{\theta}) = \langle \psi(\boldsymbol{\theta}) | \hat{H}(R) | \psi(\boldsymbol{\theta}) \rangle \ge E_0(R),$$

recovering the equilibrium bond length $R_{\mathrm{eq}} \approx 0.74\,\text{\AA}$ ($E_0 \approx -1.137\,\mathrm{Ha}$) and smooth dissociation behavior across bond stretches.
- **Production-Grade Scientific Packaging:** Packaged with structured CLI entry points, automated `pytest` tests, `Ruff` linting, static `mypy` type checking, and optional potential-energy surface visualization utilities.
