---
title: "Quantum Many-Body Physics & Tensor-Network Simulation"
summary: "Ph.D. research at the University of Victoria developing exact diagonalization and tensor-network simulation engines in Julia and Python for quantum chemistry, molecular dynamics, and quantum communication on Linux HPC clusters."
date: 2026-09-01
external_link: ""
tags:
  - Many-Body
  - Tensor Networks
  - Quantum Chemistry
  - HPC
  - Research
links:
  - name: DMRJtensor.jl
    url: https://github.com/bakerte/DMRJtensor.jl
    icon_pack: fab
    icon: github
  - name: TensorPACK.jl
    url: https://github.com/bakerte/TensorPACK.jl
    icon_pack: fab
    icon: github
image:
  filename: featured.png
  focal_point: Smart
url_pdf: ""
url_code: ""
url_video: ""
---

## Overview

**Ph.D. Research in Chemistry — University of Victoria (2026 – Present)**
**Advisor:** [Prof. Thomas Baker](https://www.uvic.ca/science/chemistry/people/faculty/profiles/baker-thomas.php)

Developing high-performance numerical quantum many-body methods for strongly correlated molecular systems, non-equilibrium dynamics, and quantum communication channels using tensor networks and exact diagonalization on Linux HPC clusters.

## Research Directions

- **Tensor-Network Electronic Structure & Dynamics:** Applying matrix product states (MPS), density matrix renormalization group (DMRG), and time-evolution algorithms to active-space molecular Hamiltonians and coupled spin–fermion chains.
- **High-Performance Julia Tooling:** Contributing core dense and symmetry-conserving linear algebra optimizations directly to [DMRJtensor.jl](https://github.com/bakerte/DMRJtensor.jl) and [TensorPACK.jl](https://github.com/bakerte/TensorPACK.jl).
- **HPC Memory & Parallel Scaling:** Designing cache-aware contraction schedules and multi-threaded cluster pipelines to extend accessible bond dimensions and system sizes without compromising numerical precision.

## Mathematical Formulation

Electronic structure and lattice many-body problems are encoded in second-quantized Hamiltonians of the form

$$\hat{H} = \sum_{p,q} h_{pq}\, c_p^\dagger c_q + \frac{1}{2} \sum_{p,q,r,s} g_{pqrs}\, c_p^\dagger c_q^\dagger c_r c_s,$$

mapped onto symmetry-block-diagonal Matrix Product Operators (MPOs) exploiting particle-number ($U(1)$) and spin conservation to accelerate variational ground-state optimization and real-time evolution.
