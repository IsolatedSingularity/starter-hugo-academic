---
title: "QLDPC"
summary: "Built an interactive 3D quantum circuit builder and quantum error-correction toolkit in Python while leading BTQ Technologies' four-person quantum software team, combining surface/LDPC code construction, Tanner-graph visualization, Qiskit circuit generation, and belief-propagation decoding."
date: 2025-06-01
external_link: ""
tags:
  - Work
  - Quantum Error Correction
  - Python
  - Qiskit
links:
  - name: GitHub
    url: https://github.com/btq-ag/QLDPC
    icon_pack: fab
    icon: github
image:
  focal_point: Smart
url_code: ""
url_video: ""
---

## Overview

Developed at [BTQ Technologies](https://www.btq.com/) (in collaboration with [Prof. Gavin Brennen](https://researchers.mq.edu.au/en/persons/gavin-brennen)), **QLDPC** is a modular Python toolkit for constructing, visualizing, and decoding quantum low-density parity-check (qLDPC) and topological surface codes.

## Key Capabilities

- **Interactive 3D Circuit & Code Construction:** Visual builder for laying out data qubits, $X$/$Z$ ancilla stabilizers, and syndrome extraction schedules in 3D space with guided multi-step QEC tutorials.
- **Tanner-Graph & CSS Code Engine:** Programmatic construction of Calderbank–Shor–Steane (CSS) parity-check matrices $H_X, H_Z$ satisfying the orthogonality constraint $H_X H_Z^T = 0 \pmod 2$.
- **Belief-Propagation Decoding & Qiskit Export:** Integrates iterative belief-propagation (BP) syndrome decoding alongside automated Qiskit circuit generation for benchmarking logical error rates under depolarizing and erasure noise.
- **Team & Engineering Practices:** Led planning, code review, modular packaging, and automated testing across a four-person quantum software team.
