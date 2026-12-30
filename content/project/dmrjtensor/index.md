---
title: "DMRJtensor.jl & TensorPACK.jl"
summary: "Core contributor to DMRJtensor.jl, a general-purpose Julia tensor-network library, and TensorPACK.jl, its dense and symmetry-conserving tensor linear algebra engine for high-performance many-body simulation on Linux HPC clusters."
date: 2026-09-01
external_link: ""
tags:
  - Work
  - Julia
  - Tensor Networks
  - HPC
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
url_code: ""
url_video: ""
---

## Overview

**DMRJtensor.jl** is a general-purpose Julia library for matrix product states (MPS), matrix product operators (MPO), and density matrix renormalization group (DMRG) algorithms, built atop **TensorPACK.jl**, which provides its dense and Abelian/quantum-number symmetry-conserving tensor linear algebra backend.

## Engineering Focus

- **High-performance tensor contractions:** Optimizing index permutations, block-sparse memory layouts, and SVD/QR decompositions for large bond dimensions $\chi$ on multi-core Linux HPC nodes.
- **Numerical reliability & testing:** Validating ground-state convergence, time-evolution stability (TEBD / TDVP), and symmetry-sector conservation across integrable and non-integrable spin and fermionic lattice models.
- **Scalable research workflows:** Integrating library improvements directly into production finite-size scaling and quantum many-body dynamics pipelines at the University of Victoria (with [Prof. Thomas Baker](https://www.uvic.ca/science/chemistry/people/faculty/profiles/baker-thomas.php)).

## Mathematical Context

For a 1D quantum many-body state represented as a Matrix Product State with physical dimension $d$ and bond dimension $\chi$,

$$|\psi\rangle = \sum_{\sigma_1,\dots,\sigma_N} \mathrm{Tr}\!\left(A^{\sigma_1} A^{\sigma_2} \cdots A^{\sigma_N}\right) |\sigma_1 \cdots \sigma_N\rangle,$$

variational two-site DMRG updates minimize the Rayleigh quotient $\langle \psi | \hat{H} | \psi \rangle / \langle \psi | \psi \rangle$ while truncating singular values to control entanglement entropy growth across bipartitions.
