# Validation practice and realism choices for gprMax / FDTD GPR modelling

Scope: how gprMax and FDTD GPR models are checked against analytic, laboratory and field data; which simulation choices matter most for realism; what that means for our fidelity gate (gprMax 4.0.2, 2D TMz, Hertzian dipole + Ricker, 2 mm cells, PML, null-scene subtraction, 10 cm cylinders and slabs in eps 4 sand and eps 8.4 limestone at 400 and 800 MHz).

Source-quality note: several primary PDFs (UWL and Northumbria repositories, the Aberdeen copy of the JSTARS paper) blocked automated fetching during this session. Where a claim comes only from a search-result abstract or snippet, it is marked "(abstract only)". Citations marked "(bibliographic detail from background knowledge, not re-verified this session)" should be checked before they go into a manuscript.

---

## 1. How was gprMax itself validated (analytic and measured), and with what agreement?

### Takeaway
The core solver is validated mainly against **analytic free-space and half-space solutions**: Hertzian dipole fields to about 1%, Mie sphere RCS to under 1 dB RMS, and dispersive half-spaces to around 1e-3 relative error. **Antenna models** are validated against **laboratory measurements** (free-space crosstalk, metal plate, water, lossy emulsions), reported qualitatively as "good agreement". There is no published gprMax-versus-field B-scan benchmark with a standard metric. A 2D dielectric-cylinder exact-series comparison exists only in the current (v4-era) documentation, for SAR, not for GPR traces.

### Cited Findings
- Software paper: Warren, C., Giannopoulos, A., Giannakis, I. (2016). "gprMax: Open source software to simulate electromagnetic wave propagation for Ground Penetrating Radar." *Computer Physics Communications* 209, 163-170. DOI 10.1016/j.cpc.2016.08.020. Volume and pages were confirmed via [UWL repository listing](https://repository.uwl.ac.uk/5367/7/1-s2.0-S0010465516302533-main.pdf); the DOI comes from background knowledge. The full text could not be fetched (bot protection), so its specific validation figures were not verified this session.
- gprMax documentation, **free-space Hertzian dipole vs analytic solution** (`hertzian_dipole_fs` in `tests/analytical_solutions`): 100 mm cube, 1 mm cells, Gaussian-prime 1 GHz source, 3 ns window. Maximum difference is about **1% in the field component parallel to the dipole (Ez)**, about 0.5% in the other E components and about 0.25% in H - [gprMax docs, Analytical comparisons](https://docs.gprmax.org/en/latest/comparisons_analytical.html); also [readthedocs mirror](https://gprmax.readthedocs.io/en/latest/comparisons_analytical.html).
- Current docs also list (selected, GPR-relevant):
  - **Plane wave on dispersive half-spaces** (non-dispersive, 1- and 3-pole Debye, Lorentz, Drude; 0.25-8 GHz): magnitude RMS 3.3e-4 to 1.2e-3; phase RMS ≤ 0.021°. Fresh water and 10%-VWC clay are compared against complex Fresnel coefficients, with no numeric error given.
  - **PEC sphere RCS vs Mie** (r = 16 mm, 0.5 mm cells, ka 0.25-3.02): RMS 0.44 dB, max 0.95 dB. **Lossless εr = 4 dielectric sphere vs Mie**: RMS 0.27 dB, max 0.72 dB.
  - **Debye-soil sphere** (radius 60 cells, 25-525 MHz, three soils): relative L2 error 3.1-3.6% with dielectric averaging vs **8.9-13.7% staircased**.
  - **Layered-media point dipole (Çapoğlu three-layer Green's function)**: 1 mm cells give max 2.30% and RMS 0.86%; **2 mm cells give max 4.74% and RMS 1.72%**.
  - **2D lossy cylinders vs exact series (TMz and TEz)**: r = 60 mm, 0.4 mm cells, Ricker source, 12-cell PML. Muscle TMz interior L2 is 3.46% (0.72% at 0.2 mm); the maximum across cases is 15.40%. This is a SAR (interior field) test, not a scattered-trace test.
  - **GSSI-like 1.5 GHz antenna energy pattern** in a lossless εr = 5 half-space (2 mm cells): E-plane RMS falls from 9.34% to 1.38% and H-plane from 18.94% to 3.44% as observation radius grows from 0.10 to 0.58 m. The docs label this a "verification", not independent analytic evidence.
  - Source for all of the above: [gprMax docs, Analytical comparisons](https://docs.gprmax.org/en/latest/comparisons_analytical.html).
- The docs page does not state which version it documents. Its content (TE/TM `domain_mode`, KSIR far-field, SAR, eigenmode ports) matches the **v4.0.0 feature list**, so it should be treated as v4 documentation - [gprMax releases](https://github.com/gprMax/gprMax/releases).
- Developer caveat (Giannopoulos, gprMax user group): an analytic comparison is only valid if every condition behind the analytic approximation is met. He recommends normalising both results to their maxima before comparing - [gprMax Google Group](https://groups.google.com/g/gprmax/c/KqUIagCc_5A).
- **Antenna models vs measurement**:
  - Warren, C., Giannopoulos, A. (2011). "Creating finite-difference time-domain models of commercial ground-penetrating radar antennas using Taguchi's optimization method." *Geophysics* 76(2), G37-G47. DOI 10.1190/1.3548506 (DOI from background knowledge).
  - The paper builds 3D models of the **GSSI 1.5 GHz** and **MALÅ 1.2 GHz** antennas. Unknown parameters were fitted with Taguchi optimisation, and modelled and measured **free-space crosstalk** responses matched well (abstract only) - [Northumbria portal](https://researchportal.northumbria.ac.uk/en/publications/creating-finite-difference-time-domain-models-of-commercial-groun/).
- Warren, C., Giannopoulos, A. "Experimental and modeled performance of a ground penetrating radar antenna in lossy dielectrics." *IEEE JSTARS* (IEEE doc 7117350; JSTARS 9(1):29-36, 2016, from background knowledge). Radiation patterns measured in lossy dielectrics were compared with the 3D FDTD model. The abstract reports "good correlation" for main-lobe strength inside the critical-angle window and mismatch at shallow angles. Main lobes narrow as permittivity increases (abstract only) - [Northumbria eprint 31292](https://nrl.northumbria.ac.uk/id/eprint/31292).
  - A companion GPR2014 paper used oil-in-water emulsions with **εr = 5, 10, 30, 72** - [Northumbria portal](https://researchportal.northumbria.ac.uk/en/publications/radiation-characteristics-of-a-high-frequency-antenna-in-differen/). This is directly relevant to the high-permittivity Mn-oxide layer.
- Giannakis, I., Giannopoulos, A., Warren, C. (2019). "Realistic FDTD GPR antenna models optimized using a novel linear/nonlinear full-waveform inversion." *IEEE TGRS* 57(3), 1768-1778. DOI 10.1109/TGRS.2018.2869027.
  - The method uses only the basic antenna geometry and **simultaneously optimises the antenna's dielectric properties and excitation waveform** - [Northumbria portal](https://researchportal.northumbria.ac.uk/en/publications/realistic-fdtd-gpr-antenna-models-optimized-using-a-novel-linearn/); [UWL eprint](https://repository.uwl.ac.uk/id/eprint/5753/).
  - The full text was blocked, so no agreement numbers are available.
- Stadler, S., Igel, J. (2022). "Developing realistic FDTD GPR antenna surrogates by means of particle swarm optimization." *IEEE Trans. Antennas Propag.* DOI 10.1109/TAP.2022.3142335.
  - A shielded **400 MHz** commercial antenna was fitted to its reflection from a **metal plate in air**.
  - The model was then validated against measurements in **air, water, and with a metal plate in the near field**, with the authors reporting that synthetic data reproduce validation data "very accurately" (abstract only) - [Bohrium record](https://www.bohrium.com/paper-details/developing-realistic-fdtd-gpr-antenna-surrogates-by-means-of-particle-swarm-optimization/814577602973925377-2462).
  - A related Stadler et al. (2023, *Near Surface Geophysics*) dataset of measured and simulated data is public on [Zenodo 8276600](https://zenodo.org/records/8276600).
- GPU engine: Warren, C., Giannopoulos, A., Gray, A., Giannakis, I., Patterson, A., Wetter, L., Hamrah, A. (2019). "A CUDA-based GPU engine for gprMax: Open source FDTD electromagnetic simulation software." *Computer Physics Communications* 237, 208-218. DOI 10.1016/j.cpc.2018.11.007. This paper is about performance and was not re-fetched (bibliographic detail from background knowledge, not re-verified this session).
- Independent check: a 2025 EMI-FDTD code reports a lower late-time error than gprMax against the analytic Hertzian dipole in most cases - [arXiv 2505.06433](https://arxiv.org/pdf/2505.06433).

### Inferences
- "Validated" for gprMax means: (a) the **solver** reproduces canonical analytic fields to about 1% (dipole) or about 0.3-0.5 dB (sphere RCS) when well resolved; (b) **antenna models** reproduce lab crosstalk and plate or water responses after parameter fitting. Neither covers 2D TMz scattered traces from a dielectric cylinder in a half-space, which is our configuration. We therefore cannot borrow an existing agreement number. An exact-series check is feasible: a 2D dielectric cylinder in a homogeneous medium has a closed-form series solution.
- The docs' layered-dipole test shows about 2× error going from 1 mm to 2 mm cells (1.7% vs 0.9% RMS). Our 2 mm grid is at the coarse end of the validated range.

### Gaps
- Exact agreement figures inside Warren et al. (2016) CPC, the 2011 *Geophysics* antenna paper and the 2019 TGRS FWI paper (PDFs blocked).
- No published gprMax validation of a 2D TMz **half-space + buried dielectric cylinder** trace against an exact or Sommerfeld-type solution was found.

---

## 2. 2D vs 3D modelling: amplitude and phase differences, conversions, adequacy for polarity and kinematics

### Takeaway
2D TMz treats the source as an infinite line current. This gives **cylindrical spreading (A ∝ 1/√r) instead of spherical (1/r)** and a **π/4 phase shift (half-integration) relative to 3D**. The standard correction is the Bleistein filter, which is asymptotic, far-field and first-break-calibrated, and fails for later arrivals and near-field geometries. Kinematics (travel times, hyperbola apex and velocity) are preserved. Waveform shape and therefore **apparent polarity of a zero-phase wavelet is not**: a π/4 shift turns a symmetric Ricker into a partly asymmetric one.

### Cited Findings
- Delf, R., Giannopoulos, A., Bingham, R. G., Curtis, A. (2021). "A sliced-3D approach to finite-difference time-domain modeling by optimizing perfectly matched layers." *Geophysics* 86(6), H43-H52. DOI 10.1190/geo2020-0222.1 - [author PDF](https://blogs.ed.ac.uk/rbingham/wp-content/uploads/sites/971/2025/07/20211101_Delf_Geophysics_Sliced-3D.pdf).
  - 2D synthetic data "have an incorrect amplitude scaling with traveltime for which a correction must be made". In 3D A ∝ 1/r, whereas in 2D A ∝ 1/√r.
  - The 2D↔3D Green's function transform is a **π/4 phase shift plus amplitude scaling √(σ/|ω|)-type (Bleistein filter, with σ = c·r)**.
  - The transform is an asymptotic far-field (r ≫ λ) solution, "hence the near-field phase corrections are incorrect". The scaling is usually estimated for the first break and is often inaccurate in heterogeneous media and for later arrivals.
  - Citing Auer et al. (2013, *Geophysics* 78(6), R235-R247, DOI 10.1190/geo2012-0382.1), Bleistein-filter use "can result in errors after the first-break arrivals or in complex velocity models".
  - 2D TMz assumes a crossline, infinitely long z-polarised source. Inline (TEz) antennas "cannot be modeled accurately using 2D FDTD".
  - **Sliced-3D** (a thin 3D slice with 2D-invariant geometry and optimised CFS-PML): a 5-cell domain with 15-cell PML reaches a maximum amplitude error of **−70 dB (0.03%)** against a full 3D reference.
  - Without PML optimisation, a 3-cell slice shows more than −20 dB noise. Reaching −40 dB (1%) with standard PML requires about **60 cells** of crossline width.
  - In their glacier-bed example, 2D + Bleistein produced visibly larger errors than optimised sliced-3D.
  - Caveat: higher εr increases dispersion and the sensitivity to the PML parameter κmax, which "may be a limitation" for wider geoscience use.
- Craig Warren (gprMax developer) on the user group: 2D (circular wavefronts) and 3D (spherical) differ in geometric spreading and therefore amplitude decay - [gprMax Google Group thread](https://groups.google.com/g/gprmax/c/7stOGpDDUZ0) (snippet only).
- gprMax docs: 2D applies only "when the geometry and sources are invariant along one Cartesian axis"; "a Hertzian dipole represents a line source in a 2D problem". In v4, TM models are one cell thick on the invariant axis and TE models are two cells thick, with `#domain_mode: TM|TE` recommended - [gprMax docs, Guidance on GPR modelling](https://docs.gprmax.org/en/latest/gprmodelling.html).
- KIT multi-offset GPR FWI work: 2D modelling "cannot account for the spherical spreading", so a 3D-to-2D transform of field data is needed. This is common in seismics but newer for surface multi-offset GPR - [KIT publication](https://publikationen.bibliothek.kit.edu/1000172409/153527371) (snippet).

### Inferences
- **Kinematics (hyperbola shape, velocity from hyperbola fit, two-way time)** are essentially identical in 2D and 3D for a cylinder parallel to the invariant axis. Our hyperbola-velocity check is a valid 2D test.
- **Polarity**: a void reference and the target are both modelled in 2D with the same source, so the π/4 phase rotation applies equally to both. Relative polarity (target vs void, or sign sequence vs a reference) is therefore robust. Absolute wavelet shape compared with field data is not robust.
  - When matching a published field sign sequence (Peredo et al. 2024), either apply a 2D→3D half-derivative/π/4 filter to the synthetics, or compare with field data after a 3D→2D Bleistein filter.
  - Otherwise the side lobes of a Ricker shift in relative size, which can flip the "dominant lobe" sign classification.
- **Mirror-pair amplitude ratios** between two targets at similar depths are less sensitive to 2D spreading than absolute amplitudes, because the 1/√r vs 1/r difference largely cancels at equal range. Ratios across **different depths** are biased by a factor ∝ √r and should be corrected.
- **10 cm cylinders and slabs are finite in the third dimension in reality** (a bone is not an infinite cylinder). 2D TMz overstates their scattered energy relative to the direct and ground waves. A small set of 3D or sliced-3D reference runs is the community-standard way to quantify this.

### Gaps
- No source found giving a quantitative rule such as "2D adequate for polarity if X". The adequacy statements above are inferred.
- No published 2D-vs-3D comparison specifically for small, finite-length dielectric targets (bone-sized) was found.

---

## 3. Source modelling: Hertzian dipole vs detailed antenna models; wavelet shape and polarity; source wavelet estimation

### Takeaway
A Hertzian dipole with an analytic waveform is the default idealisation. Real antennas add ringing, near-field coupling to the ground, a ground-dependent radiation pattern and a different effective wavelet. The community answer is either (a) a detailed antenna model (GSSI 1.5 GHz, MALÅ 1.2 GHz, GSSI 400 MHz / 2 GHz in the gprMax toolbox), fitted to measurements, or (b) FWI-estimated source wavelets. Both change wavelet shape and therefore apparent polarity labelling.

### Cited Findings
- Warren & Giannopoulos (2011, *Geophysics* 76(2), G37-G47) built 3D FDTD GSSI 1.5 GHz and MALÅ 1.2 GHz models. Unknown internal parameters were obtained by Taguchi optimisation, matching measured free-space crosstalk - [Northumbria portal](https://researchportal.northumbria.ac.uk/en/publications/creating-finite-difference-time-domain-models-of-commercial-groun/).
- Giannakis, Giannopoulos & Warren (2019, TGRS 57(3), 1768-1778, DOI 10.1109/TGRS.2018.2869027) **jointly invert the excitation waveform and antenna dielectric properties**. Their premise is that many antenna parameters are unknown or not easily measured for commercial antennas - [Northumbria eprint 35572](https://nrl.northumbria.ac.uk/id/eprint/35572); [Northumbria portal](https://researchportal.northumbria.ac.uk/en/publications/realistic-fdtd-gpr-antenna-models-optimized-using-a-novel-linearn/).
- Stadler & Igel (2022, IEEE TAP, DOI 10.1109/TAP.2022.3142335) applied particle-swarm FWI to a **400 MHz shielded antenna** (our frequency band). They validated in air, in water and with a metal plate in the near field (abstract only) - [Bohrium](https://www.bohrium.com/paper-details/developing-realistic-fdtd-gpr-antenna-surrogates-by-means-of-particle-swarm-optimization/814577602973925377-2462).
- Warren & Giannopoulos (JSTARS, lossy dielectrics) found antenna main lobes broad at near-field observation distances, narrowing with increasing permittivity. Agreement was good within the critical-angle window and poor at shallow angles (abstract only) - [Northumbria eprint 31292](https://nrl.northumbria.ac.uk/id/eprint/31292).
- gprMax v4.0.2 release notes: GSSI 2 GHz antenna geometry/feed gaps fixed at off-grid placements, and the **GSSI 400 MHz subgrid example corrected**. This indicates a 400 MHz GSSI model exists in v4 toolboxes - [gprMax releases](https://github.com/gprMax/gprMax/releases).
- gprMax v3.1.1 added `gaussianprime` / `gaussiandoubleprime` as exact first and second derivatives of the Gaussian - [gprMax releases](https://github.com/gprMax/gprMax/releases). The gprMax "ricker" waveform is the negative, normalised second derivative of a Gaussian (from gprMax docs, background knowledge). Its polarity convention should be checked against the field system's first-break sign.
- FFDT sim-to-real study (arXiv 2610.19265): a gprMax B-scan of a 0.1 m PEC pipe at 0.2 m depth using a simple source differed from a GSSI 1.5 GHz antenna-model B-scan by up to **4.67 dB maximum normalised difference** - [arXiv 2610.19265](https://arxiv.org/pdf/2610.19265) (snippet).
  - Both B-scans are simulations, so this measures **idealised source vs antenna model**, not sim vs field. It is a useful order-of-magnitude for how much the antenna model alone changes a pipe B-scan.

### Inferences
- In 2D TMz a "Hertzian dipole" is really an infinite line current. Its far-field time signature is the π/4-rotated (half-integrated) version of the 3D dipole signature (section 2). The emitted wavelet is therefore not exactly the injected Ricker even before ground coupling.
  - To make polarity labels transferable, define polarity on the **direct/ground wave-normalised** trace: the sign of the target lobe relative to the sign of the air-ground direct wave in the same trace. Do not define it on an absolute sign.
- At 400 MHz, a Stadler-and-Igel-type fitted antenna model or a field-estimated wavelet (deconvolved from the direct wave or a metal-plate reflection) is the standard path to realism. For a polarity-and-kinematics gate, a dipole is acceptable if the gate is relative (void reference, mirror pairs).

### Gaps
- No quantitative published comparison (e.g., correlation coefficient) of Hertzian-dipole vs antenna-model traces against the same field trace was retrieved.
- The exact gprMax v4 Ricker definition and normalisation are not stated in the release notes. Verify in `gprMax/waveforms.py`. v4.0.0 states that **"source timing ... ha[s] changed"** (see section 8).

---

## 4. Grid dispersion, resolution, PML and time window; high-permittivity targets

### Takeaway
The rule is **Δl ≤ λmin/10**, with λ/20 preferred, where λmin is the shortest significant wavelength in the **highest-permittivity material**. Keep sources and targets **≥ 15 cells** from PML and keep ≥ 15-20 cells of air above the source. At 2 mm cells our grid is adequate for eps 4 and 8.4 at 800 MHz but **not for eps 30-65 at 800 MHz**. Curved targets suffer staircasing; dielectric averaging roughly halves to thirds the error.

### Cited Findings
- gprMax docs: "the discretization step should be at least ten times smaller than the shortest wavelength", 20× for better accuracy. Wavelengths in dielectrics are much shorter than in free space. A cylinder whose radius equals one or two cells "does not really look like a cylinder"; curved boundaries are staircased - [gprMax docs, Guidance on GPR modelling](https://docs.gprmax.org/en/latest/gprmodelling.html).
- Same page: ABCs work well if all sources and targets are at least **15 cells** away; **15-20 cells of air** above the source; never place sources or outputs in the PML. The default is a **first-order CFS RIPML**, with second order supported. Δt is set by the CFL condition - [gprMax docs](https://docs.gprmax.org/en/latest/gprmodelling.html).
- Delf et al. (2021): dispersion limit dx < λmin/10 (citing Giannopoulos 1998 PhD). For a Gaussian waveform, the minimum significant wavelength for dispersion (error < −40 dB) is about **λc/3** (λc = centre wavelength). Typical efficient grids are 20 < λc/dx < 100.
  - The Gedney σmax ≈ (m+1)/(150π·dx·√εr) estimate is commonly used. Higher εr increases dispersion and PML sensitivity - [Delf et al. 2021](https://blogs.ed.ac.uk/rbingham/wp-content/uploads/sites/971/2025/07/20211101_Delf_Geophysics_Sliced-3D.pdf).
- Staircase vs averaging: Debye-sphere RCS relative L2 error is 3.1-3.6% with dielectric averaging vs 8.9-13.7% staircased. The core-shell sphere improves from 8.77% to 6.01% with averaging (2.5 mm cells). The lossy-sphere SAR error falls 12.3% → 6.4% → 4.3% → 3.3% at 12/24/36/48 cells per radius - [gprMax docs, Analytical comparisons](https://docs.gprmax.org/en/latest/comparisons_analytical.html).
- gprMax v3.1.2-3.1.3 compute a built-in **dispersion analysis** (FFT over 4× pulse width to find fmax) and warn if resolution is insufficient - [gprMax releases](https://github.com/gprMax/gprMax/releases).
- v4.0.2: the CFL timestep calculation is **unchanged** from earlier versions. PML/PMC intersection errors that "could cause incorrect fields and late-time instability" were fixed, and the release advises re-running affected models - [gprMax releases](https://github.com/gprMax/gprMax/releases).

### Worked numbers for our setup (inference, from c = 0.2998 m/ns; Ricker significant content to about 2.5-3× fc)
| fc | εr | λc (cm) | λmin ≈ λc/3 (cm) | cells per λmin at 2 mm |
|---|---|---|---|---|
| 400 MHz | 4 | 37.5 | 12.5 | 62 |
| 800 MHz | 4 | 18.7 | 6.2 | 31 |
| 800 MHz | 8.4 | 12.9 | 4.3 | 22 |
| 800 MHz | 30 | 6.8 | 2.3 | 11 (marginal) |
| 800 MHz | 65 | 4.6 | 1.5 | **8 (< λ/10, fails)** |
| 400 MHz | 65 | 9.3 | 3.1 | 15 |

- A 10 cm cylinder is 25 cells in radius at 2 mm, well above the 12-24 cells-per-radius range where averaging errors drop below about 6%.
- A thin Mn-oxide layer at eps 30-65 needs **≤ 1 mm cells (800 MHz)**, or ≤ 1.5 mm with averaging. A layer thinner than about 3 cells will also be poorly resolved.

### Inferences
- Include a grid-convergence test in the fidelity gate: rerun a subset at 1 mm and require target-lobe amplitude change < about 2-3% and pick time change < 1 sample. This is standard practice in the docs' cell-size comparisons.
- Time window: at least 2× the two-way time to the deepest target plus wavelet length, with the PML far enough away that late PML reflections arrive after the window. The v4.0.2 PML fixes make this especially worth re-checking for runs made on 4.0.0/4.0.1.

### Gaps
- No gprMax-specific published guidance for very high-εr thin layers (εr 30-65) beyond the general λ/10 rule. The Delf et al. caveat on PML sensitivity at high εr is the only direct statement found.
- Default PML thickness and CFS parameters in v4 are not stated on the guidance page. They need checking in the v4 input-command docs.

---

## 5. Realism: dispersive and lossy soil, fractal heterogeneity, roughness, clutter, noise

### Takeaway
gprMax's "realistic" toolkit was built and demonstrated in the landmine framework of Giannakis et al. (2016, JSTARS). It includes Peplinski soil fitted with multi-pole Debye, fractal soil heterogeneity, fractal rough surfaces, grass/vegetation and water puddles. That paper reports that vegetation and puddles measurably affect detection in the 0.5-3 GHz band. Loss and dispersion control amplitude decay and pulse broadening. Heterogeneity and roughness control clutter, and hence detection difficulty more than polarity.

### Cited Findings
- Giannakis, I., Giannopoulos, A., Warren, C. (2016). "A realistic FDTD numerical modeling framework of ground penetrating radar for landmine detection." *IEEE JSTARS* 9(1), 37-51. DOI 10.1109/JSTARS.2015.2468597 - [Aberdeen Pure record](https://abdn.elsevierpure.com/en/publications/a-realistic-fdtd-numerical-modeling-framework-of-ground-penetrati/); [Northumbria portal](https://researchportal.northumbria.ac.uk/en/publications/a-realistic-fdtd-numerical-modeling-framework-of-ground-penetrati/).
  - 3D FDTD with two bowtie antennas and PMA-1/PMN mines. Antenna and mine models were **validated against laboratory measurements**; no numbers are given in the abstract.
  - Soil uses a frequency-dependent complex permittivity (Peplinski-type, a function of bulk density, sand particle density, clay and sand fractions and volumetric water) implemented with Debye functions. Roughness is modelled with fractals.
  - Vegetation and water puddles "can affect the performance of GPR at frequencies used for landmine detection (0.5-3 GHz)" (abstract).
  - This is the paper the request refers to as "Giannakis et al. 2016 TGRS on Peplinski soils and fractals". It is actually in JSTARS. Giannakis's 2016 Edinburgh PhD thesis ([ERA](https://era.ed.ac.uk/handle/1842/20449)) is the extended version.
- Peplinski, N. R., Ulaby, F. T., Dobson, M. C. (1995). "Dielectric properties of soils in the 0.3-1.3-GHz range." *IEEE TGRS* 33(3), 803-807. DOI 10.1109/36.387598 (bibliographic detail from background knowledge, not re-verified this session).
- gprMax dispersive models (Debye, Lorentz, Drude) match analytic plane-wave half-space reflection to magnitude RMS ≤ 1.2e-3 - [gprMax docs](https://docs.gprmax.org/en/latest/comparisons_analytical.html).
- Version-sensitive realism features ([gprMax releases](https://github.com/gprMax/gprMax/releases)):
  - **v3.1.7**: "Fractal dimension (D) is now used directly rather than using the (2D − 7) behaviour", which changes fractal results versus earlier v3. It also fixed repeated material names in Peplinski soils and grass seed propagation.
  - **v4.0.1**: corrected DebyeFit loss-error normalisation and CRIM fraction validation; "Re-run affected DebyeFit fits".
  - **v4.0.2**: corrected FFT centring can change odd-sized or single-cell fractal geometries. Independent grass random streams can change grass even on even-sized grids.
- gprMax user-group report: a user building buried-pipe models states their results are not yet realistic or consistent with real GPR scans. This illustrates the practical calibration gap - [gprMax Google Group](https://groups.google.com/g/gprmax/c/nqch6Vb_LZc).

### Inferences
- **For polarity**: polarity is set by the reflection-coefficient sign (target εr vs host εr) and by the wavelet. Loss and dispersion broaden and delay but rarely flip the dominant lobe for a strong contrast. They can flip it when the target contrast is weak (bone vs sand with similar εr) or when thin-layer tuning occurs (Mn-oxide layer thickness about λ/4).
  - The highest-priority realism additions for polarity are therefore (i) the realistic wavelet or antenna, (ii) conductivity and dispersion of the host, and (iii) thin-layer resolution.
- **For detection**: fractal heterogeneity of the host (εr variance), rough surface and noise dominate, because they set the clutter floor that a 10 cm target must exceed.
- Null-scene subtraction removes direct wave and layering but, in a heterogeneous model, it also removes the host's fractal clutter if the same seed is used. To mimic field background removal (mean-trace subtraction), the field-like test should use mean-trace or median background removal, not a perfect null scene.

### Gaps
- No published ranking quantifying the relative effect (in dB or detection rate) of each realism factor for small dielectric targets was found.
- Noise models (e.g., coloured noise matched to field spectra) are common in ML sim-to-real papers but were not retrieved with citable numbers in this session.

---

## 6. Published gprMax synthetic vs field B-scan comparisons over known targets; metrics

### Takeaway
Synthetic-vs-field comparisons are mostly **qualitative**: hyperbola shape, arrival time and visual similarity. Quantitative work is concentrated in antenna-model calibration (lab), FWI (misfit after inversion) and ML sim-to-real (downstream detection accuracy). We found no standard benchmark metric. Commonly used metrics are normalised max difference in dB, normalised L2/RMS error, trace correlation, and travel-time error.

### Cited Findings
- FFDT sim-to-real (arXiv 2610.19265): a gprMax PEC pipe (0.1 m at 0.2 m depth) B-scan differed by **4.67 dB maximum normalised difference** from an antenna-model ("RealGPR", GSSI 1.5 GHz model) B-scan. After their transfer method it was "almost identical" over 0.5-2.0 GHz. The comparison is sim-to-sim - [arXiv 2610.19265](https://arxiv.org/pdf/2610.19265) (snippet).
- Pipeline hyperbola detection: 1,200 gprMax B-scans were used for training and field B-scans from three South Korean sites for Sim2Real evaluation. No direct synthetic-field correlation metric was reported - [arXiv 2506.06311](https://arxiv.org/pdf/2506.06311) (snippet).
- Urban cavity classification: 2D and 3D gprMax forward modelling of cavity responses was "validated with field measurements from concrete layers" - [Springer s44288-024-00069-3](https://link.springer.com/article/10.1007/s44288-024-00069-3) (snippet; metric not seen).
- Church crypt cavity: synthetic FDTD cavity data compared with GPR from St. Catherine's church, Banská Štiavnica - [Contributions to Geophysics and Geodesy](https://journals.savba.sk/index.php/cgg/article/download/5823/1658/31935) (snippet).
- Sinkhole study (2025): gprMax simulations "employed to validate field interpretations and examine the influence of dielectric contrasts, depth, and material properties" - [Springer s40808-025-02676-6](https://link.springer.com/10.1007/s40808-025-02676-6) (snippet).
- Delf et al. (2021) error metric (from Roden & Gedney 2000, Taflove & Hagness 2005): error(t) = 20 log10(|E − Eref| / max|Eref|). **−40 dB (1%)** is proposed as the target below a typical radargram's SNR - [Delf et al.](https://blogs.ed.ac.uk/rbingham/wp-content/uploads/sites/971/2025/07/20211101_Delf_Geophysics_Sliced-3D.pdf).
- Giannakis et al. (2016, JSTARS) validated mine and antenna models against **laboratory** measurements (abstract) - [Aberdeen Pure](https://abdn.elsevierpure.com/en/publications/a-realistic-fdtd-numerical-modeling-framework-of-ground-penetrati/).

### Inferences
- The defensible metric set for our gate, mirroring practice:
  1. **Travel-time error** of target apex vs analytic t = 2z·√εr/c (target: < 1 sample or < 2%).
  2. **Hyperbola-fit velocity error** (< 2-3%).
  3. **Normalised max error in dB** vs a reference model (finer-grid, sliced-3D or exact series), with a −30 to −40 dB target.
  4. **Zero-lag normalised cross-correlation** of the target wavelet vs reference (e.g., > 0.95).
  5. **Amplitude ratios** (mirror pairs, target/direct-wave) within a stated tolerance.

### Gaps
- No peer-reviewed paper was found reporting a correlation coefficient between a gprMax B-scan and a field B-scan over a known pipe, void or rebar with a published number. Such studies may exist (e.g., in *Remote Sensing* or *NDT&E*) but were not surfaced.

---

## 7. Modelling of bone/fossils, karst cavities or similar small dielectric targets

### Takeaway
FDTD forward modelling of fossils is rare and described by its own authors as "poorly exploited". The closest analogues are FDTD-plus-trenching at a fossil site in Italy, trace-level forward modelling of a whale skeleton and an Ica Desert fossil-Lagerstätte (400 MHz), and a dissertation measuring bone permittivity and comparing sandbox GPR on bison bone with models. No gprMax study of limestone karst cavities validated against field data was confirmed.

### Cited Findings
- *Geosciences* (Sept 2021): FDTD modelling plus GPR attribute analysis of buried fossil structures at Bargiano (Italy). Targets of different size, depth and geometry were simulated and results checked against **trenching**. The workflow is described as poorly exploited in paleontology - [DOAJ record](https://doaj.org/article/6ddb23a70ed844cb81c64f5dbce614c7) (abstract only).
- Schettino et al. (2024). "Detection of vertebrate skeletons by ground penetrating radars: an example from the Ica Desert Fossil-Lagerstätte." *Remote Sensing* 16(20), 3858. DOI 10.3390/rs16203858.
  - A partly buried whale skeleton was used as a test, followed by the Ica Desert (Peru) with a **400 MHz** antenna.
  - Trace analysis used forward modelling of key traces to map electric-property anomalies - [MDPI](https://mdpi.com/2072-4292/16/20/3858); [DOAJ](https://doaj.org/article/ce8365760bdf4d58bf6c0893f4be9db4) (abstract only).
- Schneider (2017) PhD dissertation, University of Kansas: measured bone dielectric properties and ran sandbox GPR on buried bison bone compared with numerical models. GPR imaged the horizontal and vertical extent of buried bone, and **weathering and bone dip both affected reflection strength** - [KGS PDF](https://www.kgs.ku.edu/Odyssey/Theses/Schneider_Dissertation_2017.pdf) (snippet).
- Meglich (2000), "Use of ground penetrating radar in detecting fossilized dinosaur bones" (Colorado), is cited in *Comptes Rendus Palevol* (2012) - [CR Palevol PDF](https://sciencepress.mnhn.fr/sites/default/files/articles/pdf/comptes-rendus-palevol2012v11f6a05.pdf). Its methods were not retrieved.
- Limestone mine with exposed karst cave and fractures surveyed with field GPR; no gprMax model was confirmed in the snippet - [VTechWorks](https://vtechworks.lib.vt.edu/bitstreams/ed122178-63ef-4ccc-898b-68717e0f7f11/download).

### Inferences
- Schneider's finding that **dip and weathering** change reflection strength implies our mirror-pair and amplitude checks should include orientation (dip) variants. A 2D TMz infinite cylinder cannot represent dip, which is another argument for a few 3D checks.
- Schettino et al.'s 400 MHz trace-level forward modelling of skeletons is the nearest published methodological analogue for a polarity-on-trace approach in a fossil setting.

### Gaps
- No gprMax-specific bone or fossil model with quantitative sim-to-field agreement was found.
- No gprMax karst-in-limestone validation with metrics was confirmed.
- Peredo et al. (2024) was not researched here (out of scope for this note).

---

## 8. gprMax v4 vs v3 differences that affect fidelity (flagged)

### Takeaway
**v4 is explicitly not bit-for-bit compatible with v3.** Source timing, magnetic-material treatment, Drude conductivity and snapshot timing changed. The release notes tell users to "Revalidate numerical reference results". v4.0.1 and v4.0.2 then fixed DebyeFit, plane-wave, PML-face calibration, PML/PMC intersection and fractal-centring issues. Any reference waveform or published comparison made with v3 (including all the 2011-2021 validation papers above) must be re-run before it is used as a gate reference for 4.0.2.

### Cited Findings
- Source: [gprMax GitHub releases](https://github.com/gprMax/gprMax/releases).
  - **v4.0.0 "Caol Ila"**: CPU/OpenMP, CUDA, OpenCL and Metal backends; Huygens subgridding; 2D TE/TM models with PEC/PMC symmetry boundaries; TFSF plane waves; KSIR near-to-far field; `.h5` outputs.
    - "Source timing, magnetic-material treatment, Drude conductivity and snapshot timing have changed"; "v4 is not a bit-for-bit replacement for v3"; "Revalidate numerical reference results".
  - **v4.0.1**: corrects discrete plane-wave curl coefficients on unequal cell spacings, makes PML entrance-plane calibration consistent across faces, and corrects DebyeFit loss-error normalisation and CRIM validation.
  - **v4.0.2**: corrects PML/PMC intersections that "could cause incorrect fields and late-time instability"; DPW absorbing layers are longer by default; FFT centring for fractals and grass random streams changed; the GSSI 2 GHz geometry and GSSI 400 MHz subgrid example were fixed; the CFL timestep calculation is unchanged.
  - **v3.1.7**: fractal dimension D is used directly (results differ from earlier v3) and Peplinski naming is fixed. **v3.1.5**: optional MRIPML and a GPU PML fix. **v3.1.4**: 2D source-polarisation checks.

### Inferences
- If any of our gate's reference waveforms or thresholds were tuned on 4.0.0 or 4.0.1, re-run them on 4.0.2. Late-time instability from the PML/PMC intersection bug would show up as spurious late arrivals in null-scene-subtracted traces.
- The v4 "source timing" change means absolute pick times may shift relative to v3-era published synthetics. Use relative times (target minus direct wave) in the gate.

### Gaps
- The exact nature of the v4 "source timing" change (e.g., Ricker delay or normalisation) was not documented on the releases page.

---

## 9. Recommendations for our fidelity gate (synthesis; inference unless cited)

1. **Add an exact-solution anchor (solver level).** Compare a 2D TMz line source plus a 10 cm dielectric cylinder in a homogeneous host (eps 4 and 8.4) against the exact cylindrical-harmonic series solution.
   - Report the normalised max error in dB and the scattered-pulse correlation. The community-standard target is −40 dB, about 1% ([Delf et al. 2021](https://blogs.ed.ac.uk/rbingham/wp-content/uploads/sites/971/2025/07/20211101_Delf_Geophysics_Sliced-3D.pdf)).
   - The analytic-check precedent is the gprMax docs' about 1% Hertzian-dipole test ([docs](https://docs.gprmax.org/en/latest/comparisons_analytical.html)).
2. **Grid convergence.** Rerun a subset at 1 mm cells. Require less than about 2-3% change in target-lobe amplitude and less than 1 sample of pick shift.
   - **Mandatory for any eps ≥ 30 layer at 800 MHz**: 2 mm gives fewer than 10 cells per λmin at eps 65 (section 4 table; λ/10 rule in [gprMax docs](https://docs.gprmax.org/en/latest/gprmodelling.html)).
   - Enable dielectric averaging for curved targets, which gives about 3× lower error than staircasing per the [docs](https://docs.gprmax.org/en/latest/comparisons_analytical.html).
3. **PML / boundary check.** Verify that targets and sources are ≥ 15 cells from the PML and that the source has ≥ 15-20 cells of air above it ([docs](https://docs.gprmax.org/en/latest/gprmodelling.html)).
   - Run one "doubled domain" comparison and require a late-time residual below −40 dB.
   - Confirm that all references were produced on 4.0.2 ([releases](https://github.com/gprMax/gprMax/releases)).
4. **Keep the existing checks.** Void-reference polarity, mirror-pair ratios and hyperbola velocity are sound, but make them robust to known 2D artefacts:
   - Define polarity **relative to the direct/ground wave** in the same trace. Do not use the absolute sign.
   - Correct amplitude ratios across different depths for 2D spreading (√r), or restrict mirror pairs to equal depth.
   - Velocity from hyperbola fitting should match the input εr to within about 2%. This is unaffected by 2D vs 3D.
5. **Wavelet-shape sensitivity before matching Peredo et al. (2024).** Reproduce the published spike sign sequence under (a) raw 2D TMz, (b) a 2D→3D-corrected wavelet (π/4 phase plus half-derivative, Bleistein-type), and (c) ideally a GSSI 400 MHz or Stadler-and-Igel-type fitted antenna. The 2D/3D correction method follows [Delf et al. 2021](https://blogs.ed.ac.uk/rbingham/wp-content/uploads/sites/971/2025/07/20211101_Delf_Geophysics_Sliced-3D.pdf) and [Stadler & Igel 2022](https://www.bohrium.com/paper-details/developing-realistic-fdtd-gpr-antenna-surrogates-by-means-of-particle-swarm-optimization/814577602973925377-2462).
   - Pass only if the sign sequence holds in (a) and (b). If it flips, polarity is wavelet-dependent and must be field-calibrated.
6. **Small 3D or sliced-3D spot check.** Use a finite-length cylinder (e.g., 30-50 cm) vs the 2D infinite cylinder to quantify 2D overstatement of target amplitude and any polarity change ([Delf et al. 2021](https://blogs.ed.ac.uk/rbingham/wp-content/uploads/sites/971/2025/07/20211101_Delf_Geophysics_Sliced-3D.pdf)).
   - Dip variants are also motivated by [Schneider 2017](https://www.kgs.ku.edu/Odyssey/Theses/Schneider_Dissertation_2017.pdf).
7. **Realism tier, separate from the fidelity tier.** Add Peplinski/Debye loss, fractal host heterogeneity and rough surface ([Giannakis et al. 2016](https://abdn.elsevierpure.com/en/publications/a-realistic-fdtd-numerical-modeling-framework-of-ground-penetrati/)).
   - Use field-style background removal (mean trace) instead of a perfect null scene for the realism tier.
   - Treat these as detection-difficulty factors and report polarity stability across seeds (e.g., the fraction of seeds preserving sign).
8. **Report agreement in standard metrics.** Use dB normalised max error, normalised L2, zero-lag correlation, travel-time error (%), velocity error (%) and amplitude-ratio error (%), so results are comparable with the published practice summarised above.
