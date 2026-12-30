---
title: "Eigenstate Thermalization Hypothesis"
summary: "M.Sc. Thesis at the University of Victoria studying thermalization, ensemble measures, level-spacing statistics, and finite-size scaling across integrable and non-integrable quantum many-body models using exact diagonalization and tensor networks."
date: 2026-04-01
external_link: ""
tags:
  - Many-Body
  - Quantum Chaos
  - Tensor Networks
  - HPC
  - Research
links:
  - name: Thesis (UVicSpace)
    url: https://dspace.library.uvic.ca/items/e9304bda-b6e9-47d1-bce2-a0b6b465f239
    icon_pack: fas
    icon: link
  - name: DMRJtensor.jl
    url: https://github.com/bakerte/DMRJtensor.jl
    icon_pack: fab
    icon: github
  - name: TensorPACK.jl
    url: https://github.com/bakerte/TensorPACK.jl
    icon_pack: fab
    icon: github
image:
  filename: featured.jpg
  focal_point: Smart
url_pdf: "https://dspace.library.uvic.ca/items/e9304bda-b6e9-47d1-bce2-a0b6b465f239"
url_code: ""
url_video: ""
---

## Overview

**M.Sc. Thesis in Physics (*Scaling Analysis and Ensemble Measures in Quantum Systems*, 2024–2026)**
**Advisor:** [Prof. Thomas Baker](https://www.uvic.ca/science/chemistry/people/faculty/profiles/baker-thomas.php) · **Funding:** NSERC CREATE, BCGS, UVic FGS

A computational investigation of how isolated quantum many-body systems equilibrate and thermalize under unitary dynamics, contrasting integrable regimes against chaotic, non-integrable regimes across system size, coupling parameters $(J, \Delta)$, and initial-state ensembles.

## Methods & Computational Pipelines

- **Exact Diagonalization & Tensor-Network Evolution:** Built reproducible Python and Julia workflows executing large-scale exact diagonalization and MPS time evolution on Linux HPC clusters.
- **Spectral & Ensemble Diagnostics:** Quantified adjacent level-spacing ratio statistics (Poisson vs. Gaussian Orthogonal Ensemble / Wigner–Dyson), diagonal vs. microcanonical ensemble distances, and coherence-relevant relaxation timescales.
- **Research Coordination:** Coordinated two junior researchers, assigning computational sweeps, mentoring analysis methodology, and integrating results into the unified scaling pipeline.

## Theoretical Framework

Under the Eigenstate Thermalization Hypothesis (ETH), matrix elements of a local observable $\hat{O}$ in the energy eigenbasis $\{|E_\alpha\rangle\}$ satisfy

$$\langle E_\alpha | \hat{O} | E_\beta \rangle = \mathcal{O}(\bar{E})\,\delta_{\alpha\beta} + e^{-S(\bar{E})/2}\, f_{\hat{O}}(\bar{E}, \omega)\, R_{\alpha\beta},$$

where $\bar{E} = (E_\alpha + E_\beta)/2$, $\omega = E_\beta - E_\alpha$, $S(\bar{E})$ is the thermodynamic entropy, and $R_{\alpha\beta}$ is a pseudo-random variable with zero mean and unit variance. Finite-size scaling tracks the exponential suppression of off-diagonal fluctuations as Hilbert-space dimension grows.
