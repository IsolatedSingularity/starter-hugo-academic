---
# Leave the homepage title empty to use the site title
title:
date: 2022-10-24
type: landing

sections:
  - block: about.biography
    id: about
    content:
      title: Welcome, Traveler.
      username: admin
    design:
      background:
        image:
          filename: bio.jpg
          filters:
            brightness: 0.72
          size: cover
          position: center
          parallax: false
          text_color_light: true

  - block: portfolio
    id: work
    content:
      title: Work
      text: |
        <div class="jm-section-intro"><em>Production quantum software, open-source Julia tensor-network libraries, and post-quantum cryptographic systems. Includes systems architected and shipped as Head of Quantum Software at <a href="https://www.btq.com/" target="_blank" rel="noopener noreferrer">BTQ Technologies</a> (2023–2026) with collaborator <a href="https://researchers.mq.edu.au/en/persons/gavin-brennen" target="_blank" rel="noopener noreferrer">Prof. Gavin Brennen</a>, leading a four-person team across error correction, distributed consensus, quantum randomness, and threat analytics.</em></div>
      filters:
        folders:
          - project
        tags:
          - Work
    design:
      columns: '1'
      view: showcase
      background:
        image:
          filename: canal.jpg
          filters:
            brightness: 0.74
          size: cover
          position: center
          parallax: false
          text_color_light: true

  - block: collection
    id: publications
    content:
      title: Publications
      text: |
        <div class="jm-section-intro"><em>My M.Sc. thesis in quantum many-body physics and thermalization at the University of Victoria, alongside undergraduate work on the swampland criteria and de Sitter vacua in string theory published in the McGill Science Undergraduate Research Journal.</em></div>
      filters:
        folders:
          - publication
        exclude_featured: false
    design:
      columns: '1'
      view: citation
      background:
        image:
          filename: work.jpg
          filters:
            brightness: 0.68
          size: cover
          position: center
          parallax: false
          text_color_light: true

  - block: markdown
    id: talks
    content:
      title: Talks
      text: |
        <div class="jm-section-intro"><em>Selected conference, symposium, and workshop presentations spanning post-quantum consensus networks, relativistic photonics, and neural-network quantum trajectory solvers.</em></div>

        <div class="jm-talks-list">
          <article class="jm-glass-card jm-talk-card jm-reveal">
            <div class="jm-talk-body">
              <div class="jm-meta-row">
                <span class="jm-eyebrow">Quantum Days - University of Toronto, Canada</span>
                <span class="jm-eyebrow-date">Feb 2025</span>
              </div>
              <h3><a href="/talk/quantum-days-2025/">Topological Approaches to Cryptographic Protocols for Distributed Consensus Networks</a></h3>
              <p>Presented topological data analysis frameworks developed at BTQ Technologies to characterize adversarial resilience, trust partitioning, and autonomous evolution in post-quantum distributed consensus networks.</p>
              <div class="jm-card-actions">
                <a class="btn btn-outline-primary btn-sm" href="https://drive.google.com/file/d/1U6CjpCloC6ouoIY413XRLKbQauclKud8/view?usp=sharing" target="_blank" rel="noopener noreferrer" data-velvet="action.send"><i class="fas fa-desktop mr-1" aria-hidden="true"></i> Slides</a>
                <a class="btn btn-outline-primary btn-sm" href="/project/leonne/" data-velvet="toggle.on"><i class="fas fa-file-alt mr-1" aria-hidden="true"></i> Léonne Dossier</a>
              </div>
            </div>
          </article>
          <article class="jm-glass-card jm-talk-card jm-reveal">
            <div class="jm-talk-body">
              <div class="jm-meta-row">
                <span class="jm-eyebrow">8th Interstellar Symposium - McGill University, Montréal</span>
                <span class="jm-eyebrow-date">Jul 2023</span>
              </div>
              <h3><a href="/talk/interstellar-symposium-2023/">Light Interference and the Dynamical Casimir Effect in Photon Recycling</a></h3>
              <p>Presented scalar quantum field theory calculations of dynamical Casimir corrections to radiation pressure in relativistically moving mirror cavities for laser-driven light propulsion.</p>
              <div class="jm-card-actions">
                <a class="btn btn-outline-primary btn-sm" href="https://drive.google.com/file/d/1VYLasB0CmDBeGCXjdReEcT1c4UVMh_QL/view?usp=sharing" target="_blank" rel="noopener noreferrer" data-velvet="action.send"><i class="fas fa-desktop mr-1" aria-hidden="true"></i> Slides</a>
                <a class="btn btn-outline-primary btn-sm" href="/project/casimir/casimir.pdf" target="_blank" rel="noopener noreferrer" data-velvet="action.send"><i class="fas fa-file-pdf mr-1" aria-hidden="true"></i> Paper PDF</a>
              </div>
            </div>
          </article>
          <article class="jm-glass-card jm-talk-card jm-reveal">
            <div class="jm-talk-body">
              <div class="jm-meta-row">
                <span class="jm-eyebrow">Physics &amp; AI Workshop - McGill University, Montréal</span>
                <span class="jm-eyebrow-date">May 2019</span>
              </div>
              <h3><a href="/talk/physics-ai-workshop-2019/">Quantum Hamilton–Jacobi Trajectories via Recurrent Neural Networks and Crank–Nicolson</a></h3>
              <p>Presented numerical solutions of the quantum Hamilton–Jacobi equations and de Broglie–Bohm trajectories across barrier potentials using Crank–Nicolson PDE integration paired with RNNs.</p>
              <div class="jm-card-actions">
                <a class="btn btn-outline-primary btn-sm" href="/project/quantumtheory/bohmian.pdf" target="_blank" rel="noopener noreferrer" data-velvet="action.send"><i class="fas fa-file-pdf mr-1" aria-hidden="true"></i> Paper PDF</a>
                <a class="btn btn-outline-primary btn-sm" href="https://github.com/IsolatedSingularity/Quantum-Trajectories/tree/main" target="_blank" rel="noopener noreferrer" data-velvet="action.send"><i class="fab fa-github mr-1" aria-hidden="true"></i> GitHub</a>
              </div>
            </div>
          </article>
        </div>
    design:
      columns: '1'
      background:
        image:
          filename: evelmiina.jpg
          filters:
            brightness: 0.68
          size: cover
          position: center
          parallax: false
          text_color_light: true

  - block: markdown
    id: projects
    content:
      title: Research
      text: |
        <div class="jm-section-intro"><em>Computational physics and quantum information research spanning tensor-network simulation, quantum many-body thermalization, variational quantum chemistry, holographic entanglement, and astrophysical signal processing.</em></div>

        <div class="jm-filter-bar" role="tablist" aria-label="Filter research projects by area">
          <button type="button" class="jm-filter-pill is-active" data-filter="all" role="tab" aria-selected="true" data-velvet="toggle.on">All <span class="jm-filter-count">12</span></button>
          <button type="button" class="jm-filter-pill" data-filter="manybody" role="tab" aria-selected="false" data-velvet="toggle.on">Many-Body &amp; Chemistry <span class="jm-filter-count">3</span></button>
          <button type="button" class="jm-filter-pill" data-filter="quantum-gravity" role="tab" aria-selected="false" data-velvet="toggle.on">Quantum Info &amp; Gravity <span class="jm-filter-count">3</span></button>
          <button type="button" class="jm-filter-pill" data-filter="astro" role="tab" aria-selected="false" data-velvet="toggle.on">Astrophysics &amp; Cosmology <span class="jm-filter-count">3</span></button>
          <button type="button" class="jm-filter-pill" data-filter="ml-photonics" role="tab" aria-selected="false" data-velvet="toggle.on">ML &amp; Photonics <span class="jm-filter-count">3</span></button>
        </div>

        <div class="jm-tier-header jm-meta-row" data-tier="featured">
          <span class="jm-eyebrow">Current &amp; Flagship Research</span>
          <span class="jm-eyebrow-date">2022–Present</span>
        </div>

        <div class="jm-research-featured" data-tier-grid="featured">
          <article class="jm-glass-card jm-research-card jm-reveal" data-category="manybody" data-slug="phd-manybody" data-title="Quantum Many-Body Physics &amp; Tensor-Network Simulation" data-eyebrow="Ph.D. Research - UVic" data-date="2026–Present" data-img="/project/phd-manybody/featured.png" data-advisor="Prof. Thomas Baker (UVic)" data-summary="Developing high-performance numerical quantum many-body methods for quantum chemistry, molecular dynamics, and quantum communication using exact diagonalization and tensor-network algorithms on Linux HPC clusters. Core contributor to DMRJtensor.jl and TensorPACK.jl." data-methods="Tensor Networks, DMRG, Exact Diagonalization, Julia, Linux HPC, Finite-Size Scaling" data-url="/project/phd-manybody/">
            <div class="jm-research-thumb">
              <a href="/project/phd-manybody/"><img src="/project/phd-manybody/featured.png" alt="Tensor-network contraction diagram for Ph.D. quantum many-body research" loading="lazy"></a>
            </div>
            <div class="jm-research-content">
              <div class="jm-meta-row">
                <span class="jm-eyebrow">Ph.D. Research - UVic</span>
                <span class="jm-eyebrow-date">2026–Present</span>
              </div>
              <h3><a href="/project/phd-manybody/">Quantum Many-Body Physics &amp; Tensor-Network Simulation</a></h3>
              <p>Developing numerical quantum many-body methods for quantum chemistry, molecular dynamics, and quantum communication using exact diagonalization and tensor-network algorithms on Linux HPC clusters.</p>
              <p class="jm-advisor-line"><strong>Advisor:</strong> <a href="https://www.uvic.ca/science/chemistry/people/faculty/profiles/baker-thomas.php" target="_blank" rel="noopener noreferrer">Prof. Thomas Baker</a></p>
              <div class="jm-card-actions">
                <button type="button" class="btn btn-outline-primary btn-sm jm-quick-view-btn" data-velvet="drawer.open"><i class="fas fa-eye mr-1" aria-hidden="true"></i> Preview</button>
                <a class="btn btn-outline-primary btn-sm" href="/project/phd-manybody/" data-velvet="toggle.on"><i class="fas fa-book-open mr-1" aria-hidden="true"></i> Dossier</a>
                <a class="btn btn-outline-primary btn-sm" href="https://github.com/bakerte/DMRJtensor.jl" target="_blank" rel="noopener noreferrer" data-velvet="action.send"><i class="fab fa-github mr-1" aria-hidden="true"></i> DMRJtensor.jl</a>
              </div>
            </div>
          </article>
          <article class="jm-glass-card jm-research-card jm-reveal" data-category="manybody" data-slug="victoria" data-title="Eigenstate Thermalization Hypothesis" data-eyebrow="M.Sc. Thesis - UVic" data-date="2024–2026" data-img="/project/victoria/featured.jpg" data-advisor="Prof. Thomas Baker (UVic)" data-summary="Master's Thesis (Scaling Analysis and Ensemble Measures in Quantum Systems). Computational study of thermalization and the eigenstate thermalization hypothesis across integrable and non-integrable quantum many-body models using exact diagonalization and tensor networks on Linux HPC clusters." data-methods="ETH, Level-Spacing Statistics, Exact Diagonalization, Tensor Networks, Finite-Size Scaling, Julia &amp; Python" data-url="/project/victoria/">
            <div class="jm-research-thumb">
              <a href="/project/victoria/"><img src="/project/victoria/featured.jpg" alt="3D surface plot of quantum thermalization time across J and Delta" loading="lazy"></a>
            </div>
            <div class="jm-research-content">
              <div class="jm-meta-row">
                <span class="jm-eyebrow">M.Sc. Thesis - UVic</span>
                <span class="jm-eyebrow-date">2024–2026</span>
              </div>
              <h3><a href="/project/victoria/">Eigenstate Thermalization Hypothesis</a></h3>
              <p>Computational study of thermalization, level-spacing statistics, ensemble measures, and finite-size scaling across integrable and non-integrable quantum many-body models on Linux HPC clusters.</p>
              <p class="jm-advisor-line"><strong>Advisor:</strong> <a href="https://www.uvic.ca/science/chemistry/people/faculty/profiles/baker-thomas.php" target="_blank" rel="noopener noreferrer">Prof. Thomas Baker</a></p>
              <div class="jm-card-actions">
                <button type="button" class="btn btn-outline-primary btn-sm jm-quick-view-btn" data-velvet="drawer.open"><i class="fas fa-eye mr-1" aria-hidden="true"></i> Preview</button>
                <a class="btn btn-outline-primary btn-sm" href="/project/victoria/" data-velvet="toggle.on"><i class="fas fa-book-open mr-1" aria-hidden="true"></i> Dossier</a>
                <a class="btn btn-outline-primary btn-sm" href="https://dspace.library.uvic.ca/items/e9304bda-b6e9-47d1-bce2-a0b6b465f239" target="_blank" rel="noopener noreferrer" data-velvet="action.send"><i class="fas fa-link mr-1" aria-hidden="true"></i> Thesis</a>
              </div>
            </div>
          </article>
          <article class="jm-glass-card jm-research-card jm-reveal" data-category="manybody" data-slug="vqe-h2" data-title="H₂ Variational Quantum Eigensolver (VQE)" data-eyebrow="2nd-Place Finalist - Institut Quantique" data-date="May 2025" data-img="/project/vqe-h2/featured.jpg" data-advisor="UBC / Institut Quantique Quantum Chemistry Workshop" data-summary="Implemented a full molecular H₂ variational quantum eigensolver pipeline from Jordan–Wigner fermion-to-qubit mapping and Pauli-operator construction through parameterized ansatz circuits and exact-diagonalization validation, packaged as a tested CLI toolkit with visualization." data-methods="VQE, Jordan–Wigner Mapping, Quantum Chemistry, Python CLI, pytest, Ruff, mypy" data-url="/project/vqe-h2/">
            <div class="jm-research-thumb">
              <a href="/project/vqe-h2/"><img src="/project/vqe-h2/featured.jpg" alt="H2 STO-3G dissociation curve comparing exact diagonalization and Jordan-Wigner VQE" loading="lazy"></a>
            </div>
            <div class="jm-research-content">
              <div class="jm-meta-row">
                <span class="jm-eyebrow">2nd-Place Finalist - Institut Quantique</span>
                <span class="jm-eyebrow-date">May 2025</span>
              </div>
              <h3><a href="/project/vqe-h2/">H₂ Variational Quantum Eigensolver (VQE)</a></h3>
              <p>End-to-end molecular ground-state energy pipeline for H₂ from Jordan–Wigner mapping and Pauli Hamiltonians to parameterized circuits, exact-diagonalization validation, and visualization; awarded 2nd place.</p>
              <p class="jm-advisor-line"><strong>Venue:</strong> <a href="https://www.usherbrooke.ca/iq/fr" target="_blank" rel="noopener noreferrer">UBC / Institut Quantique</a></p>
              <div class="jm-card-actions">
                <button type="button" class="btn btn-outline-primary btn-sm jm-quick-view-btn" data-velvet="drawer.open"><i class="fas fa-eye mr-1" aria-hidden="true"></i> Preview</button>
                <a class="btn btn-outline-primary btn-sm" href="/project/vqe-h2/" data-velvet="toggle.on"><i class="fas fa-book-open mr-1" aria-hidden="true"></i> Dossier</a>
                <a class="btn btn-outline-primary btn-sm" href="https://github.com/IsolatedSingularity/Quantum-Chemistry-Eigensolver" target="_blank" rel="noopener noreferrer" data-velvet="action.send"><i class="fab fa-github mr-1" aria-hidden="true"></i> GitHub</a>
              </div>
            </div>
          </article>
          <article class="jm-glass-card jm-research-card jm-reveal" data-category="quantum-gravity" data-slug="desitter" data-title="de Sitter Cosmology in Quantum Gravity" data-eyebrow="B.Sc. Honours Thesis - McGill" data-date="2022–2023" data-img="/project/desitter/featured.jpg" data-advisor="Prof. Keshav Dasgupta (McGill)" data-summary="Bachelor's Honours Thesis published in the McGill Science Undergraduate Research Journal (2025). Analyzed swampland constraints on de Sitter vacua in Type IIB string theory and M-theory, constructing generalized coherent states over supersymmetric Minkowski space." data-methods="String Theory, Type IIB Compactifications, Swampland Criteria, Coherent States, QFT" data-url="/project/desitter/">
            <div class="jm-research-thumb">
              <a href="/project/desitter/"><img src="/project/desitter/featured.jpg" alt="Calabi-Yau manifold cross-section for de Sitter superstring compactifications" loading="lazy"></a>
            </div>
            <div class="jm-research-content">
              <div class="jm-meta-row">
                <span class="jm-eyebrow">B.Sc. Honours Thesis - McGill</span>
                <span class="jm-eyebrow-date">2022–2023</span>
              </div>
              <h3><a href="/project/desitter/">de Sitter Cosmology in Quantum Gravity</a></h3>
              <p>Examined swampland obstructions to de Sitter vacua in Type IIB superstring theory and reviewed generalized coherent-state compactifications; published in MSURJ (Vol. 20, Issue 1).</p>
              <p class="jm-advisor-line"><strong>Advisor:</strong> <a href="https://www.physics.mcgill.ca/~keshav/" target="_blank" rel="noopener noreferrer">Prof. Keshav Dasgupta</a></p>
              <div class="jm-card-actions">
                <button type="button" class="btn btn-outline-primary btn-sm jm-quick-view-btn" data-velvet="drawer.open"><i class="fas fa-eye mr-1" aria-hidden="true"></i> Preview</button>
                <a class="btn btn-outline-primary btn-sm" href="/project/desitter/" data-velvet="toggle.on"><i class="fas fa-book-open mr-1" aria-hidden="true"></i> Dossier</a>
                <a class="btn btn-outline-primary btn-sm" href="/project/desitter/deSitter.pdf" target="_blank" rel="noopener noreferrer" data-velvet="action.send"><i class="fas fa-file-pdf mr-1" aria-hidden="true"></i> PDF</a>
                <a class="btn btn-outline-primary btn-sm" href="https://doi.org/10.26443/msurj.v1i1.337" target="_blank" rel="noopener noreferrer" data-velvet="action.send"><i class="fas fa-link mr-1" aria-hidden="true"></i> DOI</a>
              </div>
            </div>
          </article>
        </div>

        <div class="jm-tier-header jm-tier-header--archive jm-meta-row" data-tier="archive">
          <span class="jm-eyebrow">Earlier Research Archive</span>
          <span class="jm-eyebrow-date">2018–2023</span>
        </div>

        <div class="jm-research-archive" data-tier-grid="archive">
          <article class="jm-glass-card jm-archive-card jm-reveal" data-category="quantum-gravity" data-slug="topowormholes" data-title="Holographic Qubit Entanglement Structure" data-eyebrow="NSERC USRA - UAlberta" data-date="2023" data-img="/project/topowormholes/featured.jpg" data-advisor="Prof. Igor Boettcher (University of Alberta)" data-summary="Studied extended entanglement structure in lattice-confined qubit systems with non-perturbative topological wormhole corrections to characterize tunneling amplitudes and quantum network stability." data-methods="Holography, Topological Wormholes, Qubit Entanglement, Lattice QFT" data-url="/project/topowormholes/">
            <a class="jm-archive-thumb" href="/project/topowormholes/"><img src="/project/topowormholes/featured.jpg" alt="Contour plot of holographic wormhole phase structure" loading="lazy"></a>
            <div class="jm-archive-body">
              <div class="jm-meta-row">
                <span class="jm-eyebrow">NSERC USRA - UAlberta</span>
                <span class="jm-eyebrow-date">2023</span>
              </div>
              <h4><a href="/project/topowormholes/">Holographic Qubit Entanglement Structure</a></h4>
              <p>Non-perturbative topological wormhole corrections to qubit entanglement and tunneling in lattice-confined systems. Supervisor: <a href="https://sites.ualberta.ca/~iboettch/" target="_blank" rel="noopener noreferrer">Prof. Igor Boettcher</a>.</p>
              <div class="jm-card-actions">
                <button type="button" class="btn btn-outline-primary btn-xs jm-quick-view-btn" data-velvet="drawer.open">Preview</button>
                <a class="btn btn-outline-primary btn-xs" href="/project/topowormholes/topoWormholes.pdf" target="_blank" rel="noopener noreferrer" data-velvet="action.send"><i class="fas fa-file-pdf mr-1" aria-hidden="true"></i> PDF</a>
              </div>
            </div>
          </article>
          <article class="jm-glass-card jm-archive-card jm-reveal" data-category="astro" data-slug="cosmo" data-title="Cosmic String Signal Extraction" data-eyebrow="NSERC USRA - McGill" data-date="2022" data-img="/project/cosmo/featured.jpg" data-advisor="Prof. Robert Brandenberger (McGill)" data-summary="Performed wavelet and matched-filter analysis on simulated primordial 21-cm ΛCDM backgrounds to extract U(1) cosmic-string topological-defect signatures amidst nonlinear early-universe noise." data-methods="21-cm Cosmology, Wavelet Analysis, Matched Filtering, U(1) Topological Defects" data-url="/project/cosmo/">
            <a class="jm-archive-thumb" href="/project/cosmo/"><img src="/project/cosmo/featured.jpg" alt="Cosmic string 21-cm signal heatmap" loading="lazy"></a>
            <div class="jm-archive-body">
              <div class="jm-meta-row">
                <span class="jm-eyebrow">NSERC USRA - McGill</span>
                <span class="jm-eyebrow-date">2022</span>
              </div>
              <h4><a href="/project/cosmo/">Cosmic String Signal Extraction</a></h4>
              <p>Wavelet and matched-filter extraction of U(1) cosmic-string signatures from simulated 21-cm ΛCDM maps. Supervisor: <a href="https://www.physics.mcgill.ca/~rhb/" target="_blank" rel="noopener noreferrer">Prof. Robert Brandenberger</a>.</p>
              <div class="jm-card-actions">
                <button type="button" class="btn btn-outline-primary btn-xs jm-quick-view-btn" data-velvet="drawer.open">Preview</button>
                <a class="btn btn-outline-primary btn-xs" href="/project/cosmo/cosmo.pdf" target="_blank" rel="noopener noreferrer" data-velvet="action.send"><i class="fas fa-file-pdf mr-1" aria-hidden="true"></i> PDF</a>
                <a class="btn btn-outline-primary btn-xs" href="https://github.com/IsolatedSingularity/Cosmic-String-Signals" target="_blank" rel="noopener noreferrer" data-velvet="action.send"><i class="fab fa-github mr-1" aria-hidden="true"></i> GitHub</a>
              </div>
            </div>
          </article>
          <article class="jm-glass-card jm-archive-card jm-reveal" data-category="quantum-gravity" data-slug="casimir" data-title="Photon Recycling Effects in Light Propulsion" data-eyebrow="Research - McGill" data-date="2022" data-img="/project/casimir/featured.jpg" data-advisor="Profs. Andrew Higgins &amp; Simon Caron-Huot (McGill)" data-summary="Computed dynamical Casimir effect and scalar QFT quantum corrections to radiation pressure in relativistically moving mirror cavities for laser-driven photon-recycling propulsion." data-methods="Scalar QFT, Dynamical Casimir Effect, Relativistic Boundary Conditions" data-url="/project/casimir/">
            <a class="jm-archive-thumb" href="/project/casimir/"><img src="/project/casimir/featured.jpg" alt="Cavity boundary diagram for photon recycling and dynamical Casimir effect" loading="lazy"></a>
            <div class="jm-archive-body">
              <div class="jm-meta-row">
                <span class="jm-eyebrow">Research - McGill</span>
                <span class="jm-eyebrow-date">2022</span>
              </div>
              <h4><a href="/project/casimir/">Photon Recycling Effects in Light Propulsion</a></h4>
              <p>Dynamical Casimir and scalar QFT corrections to radiation force in moving-mirror cavities. Supervisors: <a href="https://www.mcgill.ca/mecheng/people/staff/andrewhiggins" target="_blank" rel="noopener noreferrer">Prof. A. Higgins</a> &amp; <a href="https://www.physics.mcgill.ca/~schuot/" target="_blank" rel="noopener noreferrer">Prof. S. Caron-Huot</a>.</p>
              <div class="jm-card-actions">
                <button type="button" class="btn btn-outline-primary btn-xs jm-quick-view-btn" data-velvet="drawer.open">Preview</button>
                <a class="btn btn-outline-primary btn-xs" href="/project/casimir/casimir.pdf" target="_blank" rel="noopener noreferrer" data-velvet="action.send"><i class="fas fa-file-pdf mr-1" aria-hidden="true"></i> PDF</a>
                <a class="btn btn-outline-primary btn-xs" href="https://drive.google.com/file/d/1VYLasB0CmDBeGCXjdReEcT1c4UVMh_QL/view?usp=sharing" target="_blank" rel="noopener noreferrer" data-velvet="action.send"><i class="fas fa-desktop mr-1" aria-hidden="true"></i> Slides</a>
              </div>
            </div>
          </article>
          <article class="jm-glass-card jm-archive-card jm-reveal" data-category="astro" data-slug="chime" data-title="Fast Radio Burst Repeater Correlations" data-eyebrow="CHIME Group - McGill" data-date="2021" data-img="/project/chime/featured.jpg" data-advisor="Prof. Victoria Kaspi (McGill)" data-summary="Analyzed CHIME fast radio burst scintillation densities and nonlinear noise correlations to test quantum-cosmological black-hole–white-hole tunneling signatures." data-methods="CHIME Data Pipeline, Scintillation Analysis, Signal Processing, Python" data-url="/project/chime/">
            <a class="jm-archive-thumb" href="/project/chime/"><img src="/project/chime/featured.jpg" alt="Fast radio burst signal correlation curves" loading="lazy"></a>
            <div class="jm-archive-body">
              <div class="jm-meta-row">
                <span class="jm-eyebrow">CHIME Group - McGill</span>
                <span class="jm-eyebrow-date">2021</span>
              </div>
              <h4><a href="/project/chime/">Fast Radio Burst Repeater Correlations</a></h4>
              <p>CHIME scintillation density and noise-correlation pipelines investigating black-hole–white-hole FRB signatures. Supervisor: <a href="https://www.physics.mcgill.ca/~vkaspi/" target="_blank" rel="noopener noreferrer">Prof. Victoria Kaspi</a>.</p>
              <div class="jm-card-actions">
                <button type="button" class="btn btn-outline-primary btn-xs jm-quick-view-btn" data-velvet="drawer.open">Preview</button>
                <a class="btn btn-outline-primary btn-xs" href="https://github.com/IsolatedSingularity/FRB-Analysis" target="_blank" rel="noopener noreferrer" data-velvet="action.send"><i class="fab fa-github mr-1" aria-hidden="true"></i> GitHub</a>
              </div>
            </div>
          </article>
          <article class="jm-glass-card jm-archive-card jm-reveal" data-category="ml-photonics" data-slug="medphys" data-title="Tensor Networks for Cancer Radiation Doses" data-eyebrow="BSA Award - McGill MUHC" data-date="2021" data-img="/project/medphys/featured.jpg" data-advisor="Prof. Marija Popovic (McGill University Health Center)" data-summary="Trained neural-network models for radiation dose-volume tensor estimation under helical delivery geometry at MUHC to improve tumor targeting while sparing surrounding healthy tissue." data-methods="Neural Networks, Dose-Volume Tensors, Helical Radiotherapy, Medical Physics" data-url="/project/medphys/">
            <a class="jm-archive-thumb" href="/project/medphys/"><img src="/project/medphys/featured.jpg" alt="Radiation dose-volume distribution curves" loading="lazy"></a>
            <div class="jm-archive-body">
              <div class="jm-meta-row">
                <span class="jm-eyebrow">BSA Award - McGill MUHC</span>
                <span class="jm-eyebrow-date">2021</span>
              </div>
              <h4><a href="/project/medphys/">Tensor Networks for Cancer Radiation Doses</a></h4>
              <p>Neural-network dose-volume tensor estimation under helical radiotherapy delivery geometry. Supervisor: <a href="https://www.mcgill.ca/medphys/people/faculty-staff/marija-popovic" target="_blank" rel="noopener noreferrer">Prof. Marija Popovic</a>.</p>
              <div class="jm-card-actions">
                <button type="button" class="btn btn-outline-primary btn-xs jm-quick-view-btn" data-velvet="drawer.open">Preview</button>
                <a class="btn btn-outline-primary btn-xs" href="/project/medphys/medphys.pdf" target="_blank" rel="noopener noreferrer" data-velvet="action.send"><i class="fas fa-file-pdf mr-1" aria-hidden="true"></i> PDF</a>
              </div>
            </div>
          </article>
          <article class="jm-glass-card jm-archive-card jm-reveal" data-category="astro" data-slug="cherenkov" data-title="Gamma Ray Bursts in Tidal Disruption Events" data-eyebrow="SURA Award - McGill" data-date="2020" data-img="/project/cherenkov/featured.jpg" data-advisor="Prof. Kenneth Ragan (McGill)" data-summary="Performed NASA Fermi-LAT binned/unbinned likelihood, upper-limit, and extended-source analyses of superluminous supernovae and tidal disruption events to characterize high-energy gamma-ray emission." data-methods="NASA Fermi-LAT, Likelihood Analysis, High-Energy Astrophysics, Python" data-url="/project/cherenkov/">
            <a class="jm-archive-thumb" href="/project/cherenkov/"><img src="/project/cherenkov/featured.jpg" alt="Fermi-LAT gamma-ray upper-limit energy bins" loading="lazy"></a>
            <div class="jm-archive-body">
              <div class="jm-meta-row">
                <span class="jm-eyebrow">SURA Award - McGill</span>
                <span class="jm-eyebrow-date">2020</span>
              </div>
              <h4><a href="/project/cherenkov/">Gamma Ray Bursts in Tidal Disruption Events</a></h4>
              <p>NASA Fermi-LAT likelihood and upper-limit gamma-ray analyses of superluminous supernovae and TDEs. Supervisor: <a href="https://www.physics.mcgill.ca/~ragan/" target="_blank" rel="noopener noreferrer">Prof. Kenneth Ragan</a>.</p>
              <div class="jm-card-actions">
                <button type="button" class="btn btn-outline-primary btn-xs jm-quick-view-btn" data-velvet="drawer.open">Preview</button>
                <a class="btn btn-outline-primary btn-xs" href="/project/cherenkov/cherenkov.pdf" target="_blank" rel="noopener noreferrer" data-velvet="action.send"><i class="fas fa-file-pdf mr-1" aria-hidden="true"></i> PDF</a>
              </div>
            </div>
          </article>
          <article class="jm-glass-card jm-archive-card jm-reveal" data-category="ml-photonics" data-slug="quantumtheory" data-title="Quantum Trajectory Neural Networks" data-eyebrow="Research - Vanier College" data-date="2019" data-img="/project/quantumtheory/featured.jpg" data-advisor="Prof. Ivan Ivanov (Vanier College)" data-summary="Numerically solved quantum Hamilton–Jacobi equations and de Broglie–Bohm trajectories across barrier potentials using recurrent neural networks paired with the Crank–Nicolson PDE solver." data-methods="Crank–Nicolson PDE, Recurrent Neural Networks, Bohmian Mechanics, Python" data-url="/project/quantumtheory/">
            <a class="jm-archive-thumb" href="/project/quantumtheory/"><img src="/project/quantumtheory/featured.jpg" alt="de Broglie-Bohm trajectories crossing a potential barrier" loading="lazy"></a>
            <div class="jm-archive-body">
              <div class="jm-meta-row">
                <span class="jm-eyebrow">Research - Vanier College</span>
                <span class="jm-eyebrow-date">2019</span>
              </div>
              <h4><a href="/project/quantumtheory/">Quantum Trajectory Neural Networks</a></h4>
              <p>Crank–Nicolson and RNN numerical solvers for quantum Hamilton–Jacobi and Bohmian trajectories. Supervisor: <a href="https://euclid.vaniercollege.qc.ca/~iti/" target="_blank" rel="noopener noreferrer">Prof. Ivan Ivanov</a>.</p>
              <div class="jm-card-actions">
                <button type="button" class="btn btn-outline-primary btn-xs jm-quick-view-btn" data-velvet="drawer.open">Preview</button>
                <a class="btn btn-outline-primary btn-xs" href="/project/quantumtheory/bohmian.pdf" target="_blank" rel="noopener noreferrer" data-velvet="action.send"><i class="fas fa-file-pdf mr-1" aria-hidden="true"></i> PDF</a>
                <a class="btn btn-outline-primary btn-xs" href="https://github.com/IsolatedSingularity/Quantum-Trajectories/tree/main" target="_blank" rel="noopener noreferrer" data-velvet="action.send"><i class="fab fa-github mr-1" aria-hidden="true"></i> GitHub</a>
              </div>
            </div>
          </article>
          <article class="jm-glass-card jm-archive-card jm-reveal" data-category="ml-photonics" data-slug="topoconfinement" data-title="Topological Confinement of Light in Circuits" data-eyebrow="Research - Concordia" data-date="2018" data-img="/project/topoconfinement/featured.jpg" data-advisor="Prof. Pablo Bianucci (Concordia University)" data-summary="Characterized resonant electromagnetic modes in nanoscale photonic-crystal ring resonators using MIT Electromagnetic Equation Propagation (MEEP) to study topological light confinement." data-methods="MEEP FDTD, Nanophotonics, Ring Resonators, Topological Photonics" data-url="/project/topoconfinement/">
            <a class="jm-archive-thumb" href="/project/topoconfinement/"><img src="/project/topoconfinement/featured.jpg" alt="MEEP FDTD photonic crystal electric field distribution" loading="lazy"></a>
            <div class="jm-archive-body">
              <div class="jm-meta-row">
                <span class="jm-eyebrow">Research - Concordia</span>
                <span class="jm-eyebrow-date">2018</span>
              </div>
              <h4><a href="/project/topoconfinement/">Topological Confinement of Light in Circuits</a></h4>
              <p>MEEP FDTD characterization of resonant modes in nanoscale photonic-crystal ring resonators. Supervisor: <a href="https://www.concordia.ca/faculty/pablo-bianucci.html" target="_blank" rel="noopener noreferrer">Prof. Pablo Bianucci</a>.</p>
              <div class="jm-card-actions">
                <button type="button" class="btn btn-outline-primary btn-xs jm-quick-view-btn" data-velvet="drawer.open">Preview</button>
                <a class="btn btn-outline-primary btn-xs" href="/project/topoconfinement/confinement.pdf" target="_blank" rel="noopener noreferrer" data-velvet="action.send"><i class="fas fa-file-pdf mr-1" aria-hidden="true"></i> PDF</a>
              </div>
            </div>
          </article>
        </div>
    design:
      columns: '1'
      background:
        image:
          filename: rabenritter.jpg
          filters:
            brightness: 0.72
          size: cover
          position: center
          parallax: false
          text_color_light: true

  - block: markdown
    id: fellowships
    content:
      title: Fellowships & Awards
      text: |
        <div class="jm-section-intro"><em>Competitive national, provincial, and institutional scholarships supporting graduate and undergraduate research across quantum computing, physics, and chemistry.</em></div>

        <div class="jm-glass-panel jm-ledger jm-reveal">
          <div class="jm-ledger-row">
            <span class="jm-ledger-year">2026</span>
            <div class="jm-ledger-main">
              <strong>UVic Graduate Entrance Award &amp; Doctoral Fellowship</strong>
              <span>University of Victoria, Department of Chemistry</span>
            </div>
            <span class="jm-ledger-tag">$7,000 CAD</span>
          </div>
          <div class="jm-ledger-row">
            <span class="jm-ledger-year">2024–2025</span>
            <div class="jm-ledger-main">
              <strong>British Columbia Graduate Scholarship (BCGS)</strong>
              <span>Province of British Columbia &amp; UVic Department of Physics</span>
            </div>
            <span class="jm-ledger-tag">$17,500 CAD</span>
          </div>
          <div class="jm-ledger-row">
            <span class="jm-ledger-year">2024–2026</span>
            <div class="jm-ledger-main">
              <strong>NSERC CREATE — Quantum Computing Program Scholarship</strong>
              <span>University of Victoria, Department of Physics - <a href="https://verified.sertifier.com/en/verify/75051142787257/" target="_blank" rel="noopener noreferrer">Verified Credential</a></span>
            </div>
            <span class="jm-ledger-tag">$13,000 CAD</span>
          </div>
          <div class="jm-ledger-row">
            <span class="jm-ledger-year">2024–2025</span>
            <div class="jm-ledger-main">
              <strong>UVic Faculty of Graduate Studies Master's Fellowship</strong>
              <span>University of Victoria, Department of Physics</span>
            </div>
            <span class="jm-ledger-tag">$4,000 CAD</span>
          </div>
          <div class="jm-ledger-row">
            <span class="jm-ledger-year">2023</span>
            <div class="jm-ledger-main">
              <strong>NSERC USRA + FRQNT Scholarship Supplement</strong>
              <span>University of Alberta, Department of Physics</span>
            </div>
            <span class="jm-ledger-tag">$8,500 CAD</span>
          </div>
          <div class="jm-ledger-row">
            <span class="jm-ledger-year">2022</span>
            <div class="jm-ledger-main">
              <strong>NSERC USRA + FRQNT Scholarship Supplement</strong>
              <span>McGill University, Department of Physics - Also awarded SURE Engineering ($6,000, declined)</span>
            </div>
            <span class="jm-ledger-tag">$8,500 CAD</span>
          </div>
          <div class="jm-ledger-row">
            <span class="jm-ledger-year">2021</span>
            <div class="jm-ledger-main">
              <strong>Banner Student Award (BSA)</strong>
              <span>McGill University Faculty of Medicine, Medical Physics Unit</span>
            </div>
            <span class="jm-ledger-tag">$4,300 CAD</span>
          </div>
          <div class="jm-ledger-row">
            <span class="jm-ledger-year">2020</span>
            <div class="jm-ledger-main">
              <strong>Science Undergraduate Research Award (SURA)</strong>
              <span>McGill University, Department of Physics</span>
            </div>
            <span class="jm-ledger-tag">$7,000 CAD</span>
          </div>
        </div>
    design:
      columns: '1'
      background:
        image:
          filename: research.jpg
          filters:
            brightness: 0.70
          size: cover
          position: center
          parallax: false
          text_color_light: true

  - block: markdown
    id: notes
    content:
      title: Seminars & Reading Notes
      text: |
        <div class="jm-section-intro"><em>Graduate reading seminars organized at McGill alongside specialized workshops and computational physics hackathons.</em></div>

        <div class="jm-notes-grid">
          <article class="jm-glass-card jm-note-card jm-reveal">
            <div class="jm-meta-row">
              <span class="jm-eyebrow">IBM Quantum</span>
              <span class="jm-eyebrow-date">Jul 2025</span>
            </div>
            <h4>IBM Qiskit Summer School</h4>
            <p>Intensive program on advanced quantum algorithms, variational circuits, error mitigation, and quantum machine learning for near-term quantum processors.</p>
          </article>
          <article class="jm-glass-card jm-note-card jm-reveal">
            <div class="jm-meta-row">
              <span class="jm-eyebrow">Institut Quantique - 2nd Place</span>
              <span class="jm-eyebrow-date">May 2025</span>
            </div>
            <h4>Quantum Chemistry VQE Workshop</h4>
            <p>Built molecular ground-state-energy VQE tooling and interactive visualizations for H₂; awarded 2nd-place finalist at the workshop hosted by UBC and the Institut Quantique.</p>
            <div class="jm-card-actions">
              <a class="btn btn-outline-primary btn-xs" href="/project/vqe-h2/" data-velvet="toggle.on">View Project</a>
              <a class="btn btn-outline-primary btn-xs" href="https://github.com/IsolatedSingularity/Quantum-Chemistry-Eigensolver" target="_blank" rel="noopener noreferrer" data-velvet="action.send"><i class="fab fa-github mr-1" aria-hidden="true"></i> Code</a>
            </div>
          </article>
          <article class="jm-glass-card jm-note-card jm-reveal">
            <div class="jm-meta-row">
              <span class="jm-eyebrow">Graduate Seminar Organizer - McGill</span>
              <span class="jm-eyebrow-date">2022–2023</span>
            </div>
            <h4>Superstring Theory Reading Group</h4>
            <p>Organized a year-long graduate seminar studying perturbative string theory, D-branes, and compactifications using Kiritsis (<em>String Theory in a Nutshell</em>), Polchinski, and modern HEP papers.</p>
          </article>
          <article class="jm-glass-card jm-note-card jm-reveal">
            <div class="jm-meta-row">
              <span class="jm-eyebrow">Graduate Seminar Organizer - McGill</span>
              <span class="jm-eyebrow-date">Spring 2022</span>
            </div>
            <h4>Non-Abelian Gauge Theory &amp; Topological Defects</h4>
            <p>Led a reading seminar on fiber bundles, Yang–Mills curvature, and homotopy classification of topological defects following Baez (<em>Gauge Fields, Knots and Gravity</em>) and Kibble.</p>
          </article>
          <article class="jm-glass-card jm-note-card jm-note-card--wide jm-reveal">
            <div class="jm-meta-row">
              <span class="jm-eyebrow">McGill Physics Hackathon</span>
              <span class="jm-eyebrow-date">Fall 2021</span>
            </div>
            <h4>Path-Integral Double-Slit Interference via MCMC</h4>
            <p>Numerically reproduced quantum double-slit interference patterns directly from discretized Feynman path integrals using Metropolis–Hastings and Glauber dynamics Markov Chain Monte Carlo.</p>
          </article>
        </div>
    design:
      columns: '1'
      background:
        image:
          filename: onobane.jpg
          filters:
            brightness: 0.60
          size: cover
          position: center
          parallax: false
          text_color_light: true

  - block: markdown
    id: colophon
    content:
      title: ""
      text: |
        <div class="jm-colophon">
          <div class="jm-friends-line">
            Friends:
            <a href="https://beau-coup.github.io/" target="_blank" rel="noopener noreferrer" data-velvet="toggle.on">&gt;_ Alex</a>,&nbsp;
            <a href="https://maryiletey.com/" target="_blank" rel="noopener noreferrer" data-velvet="toggle.on">~~ Mary</a>,&nbsp;
            <a href="https://guillaumepayeur.github.io/" target="_blank" rel="noopener noreferrer" data-velvet="toggle.on">// Guillaume</a>,&nbsp;
            <a href="https://thomasrribeiro.com/" target="_blank" rel="noopener noreferrer" data-velvet="toggle.on">{} Thomas</a>,&nbsp;
            <a href="https://rioweil.github.io/" target="_blank" rel="noopener noreferrer" data-velvet="toggle.on">(+) Ryohei</a>,&nbsp;
            <a href="https://webdrupal.math.ubc.ca/user/3989" target="_blank" rel="noopener noreferrer" data-velvet="toggle.on">|- Dylan</a>,&nbsp;
            and <a href="https://perimeterinstitute.ca/people/hans-hopkins" target="_blank" rel="noopener noreferrer" data-velvet="toggle.on">(*) Hans</a>
          </div>
          <div class="jm-art-credits">
            Background artwork by
            <a href="https://www.tumblr.com/ionomycin" target="_blank" rel="noopener noreferrer">Ionomycin</a>,
            <a href="https://www.dominikmayer.art/" target="_blank" rel="noopener noreferrer">Dominik Mayer</a>,
            <a href="https://www.evelmiina.com/" target="_blank" rel="noopener noreferrer">Evelmiina</a>,
            <a href="https://www.instagram.com/mo_ninglj/" target="_blank" rel="noopener noreferrer">moninlj</a>,
            <a href="https://www.pixiv.net/en/users/9678597" target="_blank" rel="noopener noreferrer">Y_Y</a>,
            <a href="https://lit.link/onobane" target="_blank" rel="noopener noreferrer">Onobane</a>,
            <a href="https://www.tumblr.com/mintaii" target="_blank" rel="noopener noreferrer">mintaii</a>,
            and <a href="https://en.wikipedia.org/wiki/Notname" target="_blank" rel="noopener noreferrer" title="In art history, a notname is a provisional name for an unidentified artist">an unknown hand</a>!
          </div>
          <div class="jm-crest-wrap">
            <button type="button" class="jm-crest-btn" id="jm-crest-trigger" aria-label="Toggle observation note">
              <img src="/media/crest.png" alt="Monochrome sigil crest" width="96" height="120" loading="lazy">
            </button>
          </div>
        </div>
    design:
      columns: '1'
      background:
        color: '#000000'
        text_color_light: true
---
