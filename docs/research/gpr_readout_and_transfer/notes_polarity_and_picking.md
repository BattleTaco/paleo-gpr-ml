# Polarity determination and top-reflection picking for GPR (thin targets, tuning, lens effects)

Verification legend used throughout:
- **[V]** = verified in this session (abstract, publisher/DOI record, or full text seen).
- **[K]** = standard citation from prior knowledge, with the DOI given. The bibliographic details were **not** re-checked in this session, so check them before logging.
- **[I]** = my own derivation or inference, not a published claim.

> **Citation correction (important for the log).** The paper the project cites as "Peredo et al. 2024, Remote Sensing 16, 3858" is listed by Crossref as **Schettino, A., Ghezzi, A., Collareta, A., Pierantoni, P.P., Tassi, L., Di Celma, C. (2024). Detection of Vertebrate Skeletons by Ground Penetrating Radars: An Example from the Ica Desert Fossil-Lagerstätte. Remote Sensing 16(20), 3858. doi:10.3390/rs16203858** [V] - [Crossref](https://api.crossref.org/works/10.3390/rs16203858). No author named Peredo appears in the record. The polarity-reading method described in the abstract and companion EGU abstract is forward modelling, not deconvolution: Ricker wavelets with user-set amplitude, polarity and arrival time are fitted to single A-scans, and the result is plotted as "reflectivity diagrams" of signed spikes [V] - [EGU24-11360](https://meetingorganizer.copernicus.org/EGU24/EGU24-11360.html); [DOAJ record](https://doaj.org/article/ce8365760bdf4d58bf6c0893f4be9db4).

---

## 1. Thin-bed tuning in GPR: Widess-type limits, polarity/amplitude below λ/4 and λ/8, detectability vs resolvability

### Takeaway
Below about λ/4, the top and bottom reflections merge into one composite wavelet. Below about λ/8 (Widess), a bed whose top and bottom coefficients have opposite sign returns roughly the time derivative of the wavelet: a 90° phase rotation whose amplitude scales with thickness. In that regime the **leading lobe** still carries the sign of the top coefficient, but a zero-lag correlation with a zero-phase reference does not. In GPR the thin-bed regime reaches much further: Bradford & Deeds put the limit where thin-bed (frequency-dependent) treatment is needed at about 0.75λ, and waveform inversion has recovered properties of layers ≤ λ/8 thick.

### Cited Findings
- Widess (1973) is the classical origin of the thin-bed interference problem, as cited by Bradford & Deeds (2006) [V] - [Boise State record](https://experts.boisestate.edu/en/publications/ground-penetrating-radar-theory-and-application-of-thin-bed-offse/). Full ref [K]: Widess, M.B. (1973). How thin is a thin bed? Geophysics 38(6), 1176-1180. doi:10.1190/1.1440403. Its standard results, recorded here as [K]: the resolution limit is about λ/8. Below it, a bed bounded by equal and opposite coefficients gives a composite that approximates the wavelet's time derivative, with amplitude roughly ∝ 4πR·b/λ (b = thickness). The composite peak sits at maximum constructive interference (the tuning thickness) near λ/4.
- Kallweit & Wood (1982), The limits of resolution of zero-phase wavelets, Geophysics 47(7), 1035-1046, doi:10.1190/1.1441367 [K]. It sets the temporal resolution limit for a Ricker at about the peak-to-trough spacing (≈ 1/(2.31 f_peak)) and finds amplitude-based thickness estimation viable down to roughly λ/8.
- Bradford, J.H. & Deeds, J.C. (2006). Ground-penetrating radar theory and application of thin-bed offset-dependent reflectivity. Geophysics 71(3), K47-K57. doi:10.1190/1.2194524 [V for title, vol, issue, DOI; pages K]. They define a thin bed as thinner than one wavelength at the dominant frequency and compute the broadband response from frequency-dependent three-layer reflectivity [V] - [Boise State](https://experts.boisestate.edu/en/publications/ground-penetrating-radar-theory-and-application-of-thin-bed-offse/). Later work quotes their limiting thickness for "typical GPR" as ≈0.75λ [V, secondary] - [core.ac.uk PDF](https://core.ac.uk/download/61750018.pdf).
- The composite reflected wavelet from a thin fracture depends on the source wavelet, on the delay between top and bottom reflections, and on the **magnitude and polarity** of both reflection coefficients [V, secondary snippet]. Arosio (2016) characterised fractures by deterministic deconvolution to get the thin-bed frequency response, then fitted the deconvolved curves for fracture parameters [V, aggregator]. Full ref: Arosio, D. (2016). Rock fracture characterization with GPR by means of deterministic deconvolution. Journal of Applied Geophysics 126, 27-34. doi:10.1016/j.jappgeo.2016.01.006 [DOI V; volume and pages K] - [DOI](https://dx.doi.org/10.1016/j.jappgeo.2016.01.006).
- Babcock, E. & Bradford, J.H. (2015). Reflection waveform inversion of ground-penetrating radar data for characterizing thin and ultrathin layers of nonaqueous phase liquid contaminants in stratified media. Geophysics 80(2), H1-H11. doi:10.1190/geo2014-0037.1 [title V; volume, pages, DOI K]. They invert for thin (≤ λ/2) and ultrathin (≤ λ/8) layers using a nonlinear grid search with Monte Carlo initialisation [V] - [Boise State](https://experts.boisestate.edu/en/publications/reflection-waveform-inversion-of-ground-penetrating-radar-data-fo-2/).
- Deparis, J. & Garambois, S. (2009). On the use of dispersive APVO GPR curves for thin-bed properties estimation: Theory and application to fracture characterization. Geophysics 74(1), J1-J12. doi:10.1190/1.3008545 [V]. Their model is a thin bed in a homogeneous host with Jonscher-dispersive permittivity. They invert amplitude and phase versus offset and frequency, and recover a subvertical fracture's aperture and filling [V] - [HAL](https://hal-insu.archives-ouvertes.fr/insu-00373054).
- Grégoire, C. & Hollender, F. (2004). Discontinuity characterization by the inversion of the spectral content of ground-penetrating radar (GPR) reflections: application of the Jonscher model. Geophysics 69(6), 1414-1424. doi:10.1190/1.1836816 [**K, not verified**; this session's search found it only through citing papers]. Citing papers describe it as estimating fracture thickness and filling from GPR spectra [V, secondary] - [Arosio 2016 record](https://dx.doi.org/10.1016/j.jappgeo.2016.01.006); [Tsoflias & Hoch 2006, GRL 33, L20401](https://kuscholarworks.ku.edu/bitstream/1808/17121/1/Tsoflias_GRL_33(20)L20401.pdf). The spectral-ratio approach goes back to Grégoire's 2001 thesis [V, secondary] - [Kana et al. 2013](https://eprints.whiterose.ac.uk/id/eprint/75542/2/Kana%20et%20al%202012.pdf).
- Thin-bed AVO in GPR depends strongly on the field polarisation (TE vs TM) and on the contrasts in both ε and σ. Many LNAPL/DNAPL contaminants have lower ε and σ than water, which reverses the sign of r relative to a wetter background [V, secondary snippet of Bradford IEEE 2010 and Bradford & Deeds 2006] - [OSTI](https://www.osti.gov/servlets/purl/839383).
- At the GPR test site at Hill AFB, Deeds & Bradford (2002) linked an anomalously high-velocity (low-ε) zone, whose reflection departed from the background AVO trend, to an undetected NAPL-rich zone [V] - [SPIE 4758 record](https://www.spiedigitallibrary.org/conference-proceedings-of-spie/4758/0000/Characterization-of-an-aquitard-and-direct-detection-of-LNAPL-at/10.1117/12.462236.full).
- Schettino et al. (2024) report that their Ricker-fit reflectivity diagrams pick up features "even below the classical Ricker and Rayleigh estimates" of vertical resolution. Paired opposite-polarity reflections are interpreted as a thin layer that contrasts with its surroundings [V, abstract level] - [DOAJ](https://doaj.org/article/ce8365760bdf4d58bf6c0893f4be9db4).

### Inferences
- **[I] The void and bone references sit in different tuning regimes, which biases the cross-correlation readout.** At 400 MHz the relevant wavelength is the one *inside* the target, because the intra-target two-way time sets the overlap:
  - Air void (ε = 1, v = 0.30 m/ns): λ ≈ 0.75 m. A 10 cm void is ≈ λ/7.5 and a 4 cm void ≈ λ/19, so both are at or below the Widess λ/8 limit. Its response is close to the time derivative of the incident wavelet (90°-rotated, thickness-scaled).
  - Bone (ε ≈ 20-25, v ≈ 0.06-0.067 m/ns): λ ≈ 0.15-0.17 m. A 10 cm bone is ≈ 0.6λ_in, so its top and base echoes are nearly separated. A 4 cm slab is ≈ λ/4, the tuning maximum.
  - Consequence: aligned cross-correlation of bone against a void reference compares a near-zero-phase wavelet with a ~90°-rotated one, so the correlation coefficient at the aligned lag is inherently small and sign-unstable. This alone can produce "unreliable polarity" even with perfect physics.
- **[I] Widess-regime readout rule.** When a thin bed has r_top = r and r_base ≈ −r(1−r²) (an isolated inclusion in a uniform host), the composite is ≈ r·Δt·dw/dt. The sign of its **first (leading) lobe** equals the sign of r·w_leading, where w_leading is the leading lobe of the incident wavelet. Reading the sign of the first envelope-weighted lobe therefore still works in the Widess regime. Zero-lag correlation with an undifferentiated reference does not, because the correlation of w with dw/dt at zero lag is 0 by symmetry for a zero-phase w.
- **[I] Python test.** Sweep target thickness h from λ_in/20 to 2λ_in in gprMax (or in a 1D convolution model first) and record each readout method's sign accuracy versus h/λ_in. This gives the method's own detectability and resolvability curve.

### Gaps
- Full texts of Bradford & Deeds (2006) and Grégoire & Hollender (2004) were not accessed. The exact pages and DOI of the latter, and any GPR-specific numeric Widess limit beyond λ/8 and the ≈0.75λ AVO threshold, need checking.
- No published GPR study was found that measures polarity-reading accuracy as a function of h/λ for discrete (non-layer) targets.
- Annan (Jol 2009 chapter) and Jol (2009) resolution statements were not retrieved. Treat "λ/4 vertical resolution" textbook statements as [K].

---

## 2. Complex-trace attributes for polarity (instantaneous phase, apparent polarity, cos φ, response phase, 90° wavelets)

### Takeaway
Complex-trace analysis (Taner, Koehler & Sheriff 1979) supplies instantaneous phase φ(t), envelope A(t) and "apparent polarity". Apparent polarity is the sign of the real trace at the local envelope maximum, sometimes weighted by A. For a zero-phase wavelet, φ at the envelope peak is about 0 for positive r and about ±π for negative r. cos φ at the envelope peak is the robust continuous version. Zeng & Backus showed that 90°-rotated data make thin-bed responses single-signed and symmetric, the opposite of zero-phase. For a Widess-regime target, rotating the trace by 90° before reading polarity therefore turns the derivative-shaped response back into a single lobe.

### Cited Findings
- Taner, M.T., Koehler, F. & Sheriff, R.E. (1979). Complex seismic trace analysis. Geophysics 44(6), 1041-1063. doi:10.1190/1.1440994 [K]. Definitions in the SEG Wiki [V]: the complex trace is u(t) + i·H[u](t). The envelope is |·|, the instantaneous phase is its argument, and the instantaneous frequency is dφ/dt - [SEG Wiki: Complex-trace analysis](https://wiki.seg.org/wiki/Complex-trace_analysis). In Taner et al. "apparent polarity" is the sign of the trace at each envelope maximum, displayed with the envelope amplitude ("response" attributes are sampled at envelope peaks); response phase is φ sampled at the envelope peak and held over the lobe [K].
- Zeng, H. & Backus, M.M. (2005). Interpretive advantages of 90°-phase wavelets: Part 1 - Modeling. Geophysics 70(3), C7-C15. doi:10.1190/1.1925740 [V]. Thin-bed responses with 90° wavelets are symmetric and lack the dual-polarity behaviour of zero-phase thin-bed responses. Nonsymmetric wavelets are discouraged for interpretation [V] - [EPA HERO](https://hero.epa.gov/hero/index.cfm/reference/details/reference_id/329570). Part 2 (Geophysics 70(3), C17-C24, doi:10.1190/1.1925741) reports stratigraphic resolution of ≈λ/4 for 90°-phase data versus λ/2 for zero-phase [V] - [ScienceGate](https://next.sciencegate.app/document/10.1190/1.1925741).
- Zeng's 2003 CSEG abstract says zero-phase data are preferred only when the reflection comes from a single interface [V] - [CSEG 2003](https://old.cseg.ca/assets/files/resources/abstracts/2003/266S0131.pdf).
- GPR implementations. RGPR (R) computes the analytic signal and instantaneous phase as atan2(H[u], u) [V] - [RGPR source](https://rdrr.io/github/emanuelhuber/RGPR/src/R/complextrace.R).
- An EGU 2012 abstract argues that the plain Hilbert transform gives only an "apparent" spectrogram on GPR data and proposes ensemble EMD before the Hilbert transform [V] - [EGU2012-1412](https://meetingorganizer.copernicus.org/EGU2012/EGU2012-1412.pdf).
- Bradford & Wu (2007), The Leading Edge 26(8), 1018-1023 [K for volume and pages], used wavelet-matching instantaneous spectral analysis for 3D GPR at a contaminated site [V, title-level] - [core.ac.uk](https://core.ac.uk/download/61750486.pdf).
- Tsoflias & Hoch (2006, GRL 33, L20401) used phase differences between orthogonal antenna polarisations to locate vertical fractures and estimate their azimuth, and suggested multipolarisation data can constrain aperture and fill [V] - [KU ScholarWorks](https://kuscholarworks.ku.edu/bitstream/1808/17121/1/Tsoflias_GRL_33(20)L20401.pdf).
- GPR attribute analysis for archaeology: Zhao, W., Forte, E., Pipan, M. & Tian, G. (2013). Ground Penetrating Radar (GPR) attribute analysis for archaeological prospection. Journal of Applied Geophysics 97, 107-117. doi:10.1016/j.jappgeo.2013.04.010 [**K, not verified**].
- An EGU21 theoretical abstract warns that 180° phase shifts arise from reflection only under specific conditions. It recommends comparing reflections with the *direct* wavelet, while noting that not every antenna records that wavelet cleanly [V] - [EGU21-9234](https://meetingorganizer.copernicus.org/EGU21/EGU21-9234.html).

### Inferences
- **[I] Implementable polarity estimators.** For each, take the scattered-field apex trace s(t) and a reference wavelet w(t) with known sign, recorded under identical propagation:
  1. **Response phase.** Compute a = scipy.signal.hilbert(s). Find the first qualifying envelope peak t* (see §6). Polarity = sign(cos(φ(t*) − φ_ref)), where φ_ref is the response phase of the reference at its own envelope peak. This removes any constant phase rotation of the emitted wavelet, including the 2D-line-source effect discussed in §7.
  2. **Best-fit constant phase rotation.** Scan θ ∈ [−180°, 180°) and maximise corr(s_gate, Re{e^{iθ}·(w + iH[w])}). Report θ̂: near 0 means same sign as the reference, near 180° means opposite. **Within ±(60-120)°, declare "thin-bed / undetermined"** instead of forcing a sign. This turns the tuning problem into an explicit abstain class.
  3. **Envelope-weighted cos φ.** Use Σ A(t)²·cos(φ(t) − φ_ref) over the first lobe-group window, which is more noise-robust than a single sample.
  4. **90°-rotated readout for thin voids.** Rotate s by −90° (via the Hilbert transform) so that a Widess derivative-shaped response becomes a single lobe, then read the sign. The sign convention must be calibrated on a synthetic thin void of known r.
- **[I]** The Hilbert transform on a short, null-subtracted, noise-free gprMax trace is well behaved. On digitised literature B-scans it needs a taper and padding before the FFT; RGPR's npad argument does this.

### Gaps
- No peer-reviewed GPR paper was found that benchmarks apparent-polarity or response-phase attributes as void-versus-high-ε classifiers. The search returned only general attribute applications.
- Bahorich (coherence) is not a polarity attribute. Its relevance here is limited to multi-trace consistency checks, and no source was pulled.

---

## 3. Deconvolution and sparse-spike / spectral inversion to recover reflection-coefficient signs

### Takeaway
Thin-bed reflectivity inversion recovers signed spikes below tuning: sparse-spike (L1) inversion, basis-pursuit with even/odd dipole dictionaries, and spectral inversion (Puryear & Castagna 2008). Each requires a well-estimated wavelet, and that wavelet sets the sign convention. In GPR, sparse *blind* deconvolution (Jazayeri et al. 2019) estimates the wavelet and the sparse reflectivity together, while deterministic deconvolution with a measured or air wavelet is used for fractures. At 400 MHz on a 4 cm slab, separate spikes are not resolvable from band-limited data without a sparsity or layer prior. The prior, not the data, then supplies the "+ − +" structure.

### Cited Findings
- Puryear, C.I. & Castagna, J.P. (2008). Layer-thickness determination and stratigraphic interpretation using spectral inversion: Theory and application. Geophysics 73(2), R37-R48. doi:10.1190/1.2838274 [V]. The method inverts local spectra for time thickness and the reflection-coefficient pair, using the fact that spacing between spectral peaks and notches is a deterministic function of thickness [V] - [typeset](https://typeset.io/pdf/layer-thickness-determination-and-stratigraphic-38rovmz09q.pdf). Rubino & Velis (2009, Geophysics) note that it depends on the reflectivity model and returns only time thickness and coefficients [V] - [Rubino & Velis PDF](https://www.fcaglp.unlp.edu.ar/~velis/papers/ThinBedGeop09.pdf).
- In Puryear & Castagna's derivation [K], a two-spike pair (r1, r2) is decomposed into an even part r_e = (r1 + r2)/2 and an odd part r_o = (r1 − r2)/2. The odd part dominates for opposite-sign pairs, which is what lets sign be recovered below tuning.
- Jazayeri, S., Kazemi, N. & Kruse, S. (2019). Sparse Blind Deconvolution of Ground Penetrating Radar Data. IEEE Transactions on Geoscience and Remote Sensing 57(6), 3703-3712. doi:10.1109/TGRS.2018.2886741 [V]. It alternates a sparse-reflectivity update with a Wiener (ℓ2-ℓ2) wavelet update, uses a sparsity constraint instead of a white-reflectivity assumption, and reports robustness to noise [V] - [USF](https://digitalcommons.usf.edu/geo_facpub/2202); [PDF](https://sajadjazayeri.github.io/papers/Jazayeri_etal_2019_SBD.pdf).
- That paper's review cites Chahine et al.: sparsity maximisation improves thin-layer resolution similarly to spiking deconvolution, but needs a minimum-phase wavelet and is sensitive to that assumption [V, snippet] - [Jazayeri et al. PDF](https://sajadjazayeri.github.io/papers/Jazayeri_etal_2019_SBD.pdf).
- Xia et al. applied deterministic deconvolution to real GPR data, using as the operator the source wavelet generated in and transmitted through air [V, snippet in search results; full ref not retrieved].
- Arosio (2016) used deterministic deconvolution to recover the thin-bed frequency response of rock fractures [V] - [DOI](https://dx.doi.org/10.1016/j.jappgeo.2016.01.006).
- Gallet et al. (2023, IEEE TGRS) give a robust sparse convolutional coding inversion for GPR images. It targets hyperbola-focused imaging rather than signed reflectivity [V, title-level] - [Aalto PDF](https://acris.aalto.fi/ws/portalfiles/portal/133660908/New_Robust_Sparse_Convolutional_Coding_Inversion_Algorithm_for_Ground_Penetrating_Radar_Images.pdf).
- Classic references [K, not verified this session]:
  - Wiggins, R.A. (1978). Minimum entropy deconvolution. Geoexploration 16, 21-35. doi:10.1016/0016-7142(78)90005-4.
  - Zhang, R. & Castagna, J.P. (2011). Seismic sparse-layer reflectivity inversion using basis pursuit decomposition. Geophysics 76(6), R147-R158. doi:10.1190/geo2011-0103.1. Uses an even/odd dipole dictionary and an L1 basis pursuit.
  - Chopra, S., Castagna, J. & Portniaguine, O. (2006). Seismic resolution and thin-bed reflectivity inversion. CSEG Recorder 31(1).
  - Robinson, E.A. & Treitel, S. (1980). Geophysical Signal Analysis. Prentice-Hall. Covers Wiener and predictive deconvolution.

### Inferences
- **[I] Recommended Python pipeline** (numpy, scipy; optionally cvxpy or a hand-written FISTA):
  1. **Wavelet.** Take it from a gprMax run of a *known-sign* planar reflector at the same depth, in the same host and with the same antenna geometry. Use a PEC plate (r = −1 exactly) or a flat host-to-air half-space (r > 0). Gate the reflection and use it as w(t). The data's own sign convention is now explicit, and the 2D line-source phase (§7) and antenna response are both built in.
  2. **Sparse spikes.** Solve min_r ½‖W r − s‖² + λ‖r‖₁ with W a Toeplitz convolution matrix. Use FISTA with λ from an L-curve or from a noise estimate.
  3. **Dipole basis pursuit.** Use a dictionary of even (w(t−τ) + w(t−τ−Δ)) and odd (w(t−τ) − w(t−τ−Δ)) pairs over a grid of Δ ≥ 1 sample (Zhang & Castagna 2011). The fitted odd coefficient's sign gives the top-coefficient sign even when Δ is far below tuning.
  4. **Readout.** Polarity = sign of the earliest spike, or of the odd coefficient, whose |amplitude| exceeds a threshold. Report the residual and an abstain flag when the even and odd fits are comparable.
- **[I] About the "+ − +" triplet.** On a 4 cm bone slab at 400 MHz (≈λ_in/4), a band-limited trace cannot uniquely separate three spikes. A sparse or forward-model fit with three Ricker wavelets can reproduce the *sign sequence* but not prove it, because many spike sets fit within noise. Ways to test identifiability: bootstrap the noise, compare fits with 2 versus 3 spikes using AIC/BIC, or re-simulate at 1.6-2.6 GHz where the spikes separate. Schettino et al. (2024) used forward Ricker fitting rather than formal deconvolution [V], so their triplet is a model choice.
- **[I] Where the third spike comes from.** In a single slab, the "+" after the "− +" pair is most plausibly the first intra-slab multiple, or a separate bone/matrix interface. Its sign under multiple reflection is the product of the two internal reflection coefficients (r_base·r_top, seen from inside). Check this explicitly in 1D before attributing the spike to anatomy.

### Gaps
- No GPR paper was found that uses sparse-spike inversion specifically to recover **reflection-coefficient signs** of discrete targets (voids versus bone); the GPR uses found concern layers and fractures.
- Full references for Chahine et al. and Xia et al. were not retrieved.

---

## 4. Polarity of voids vs high-permittivity objects in GPR practice; polarity as a classifier feature

### Takeaway
Practitioners routinely use reflection polarity, relative to the direct/surface wave or a known interface, to tell air-filled voids (r > 0 in the user's convention, the "same as surface air reflection" sign) from water-filled or metallic targets (r < 0). It appears in tunnel-lining NDT, sinkhole/karst surveys, NAPL detection and fracture-fill studies. Field studies also report that fill type is often *not* reliably separable, because of wavelet complexity, geometry and tuning.

### Cited Findings
- SHRP2 (US transportation research) tunnel-inspection material says GPR finds voids behind liners from the **polarity** of the back-of-liner reflection, which "could be air or water-filled" [V] - [SHRP2 presentation](https://shrp2.transportation.org/documents/6a_Penetradar_SHRP2_Presentation_Final.pdf). The companion report computes a dielectric for the void layer. Air-filled voids give a value below the surface dielectric; water-filled voids give a higher value [V] - [NAP: SHRP2 report 22609](https://www.nap.edu/read/22609/chapter/5).
- The same report advises against relying on air-coupled GPR for defect depths in tunnel linings. In the Liberty Tunnel case, GPR flagged water-filled voids/moisture in 13.2% of the area and air-filled voids in 6.5% [V] - [NAP 22609](https://nap.nationalacademies.org/read/22609/chapter/7).
- A gprMax forward-simulation study of voids behind tunnel lining (Sensors 2022, 22(24), 9702) found that water filling enlarges the void response range and creates a "virtual image", compared with air-filled voids [V] - [PMC9783560](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9783560/).
- Another lining study (PMC12655970) describes a strong reflection from water-filled zones, attributed to high ε, and "sharp" waveforms at air-filled zones [V, snippet] - [PMC12655970](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12655970/).
- A field study of fractures found that water- and air-filled fractures could not be reliably told apart, because of the complex radar wavelet and the fracture geometry [V, snippet] - [NSF PAR 10325910](https://par.nsf.gov/servlets/purl/10325910).
- A 2025 preprint (not peer reviewed) makes two points. First, a void-roof reflection is polarity-inverted relative to the incident wave going from higher to lower ε, but inversion alone shows only an ε decrease, not that a void exists. Second, water-filled voids in dry limestone give same-sign reflections and are a common source of failed sinkhole surveys [V, low weight] - [Research Square rs-11807996](https://www.researchsquare.com/article/rs-11807996/v1).
- NAPL: low-ε, low-σ LNAPL in wet sediment produces a reflection whose sign and AVO depart from background [V] - [OSTI 839383](https://www.osti.gov/servlets/purl/839383); [Deeds & Bradford 2002, SPIE 4758](https://www.spiedigitallibrary.org/conference-proceedings-of-spie/4758/0000/Characterization-of-an-aquitard-and-direct-detection-of-LNAPL-at/10.1117/12.462236.full).
- Glacier GPR autopickers that select reflections by peak amplitude, travel time and **polarity** exist; polarity there distinguishes water-filled from air-filled englacial or basal features [V, title/abstract level only] - [IEEE 8441636](https://ieeexplore.ieee.org/abstract/document/8441636).
- Classic textbook statements [K, not verified this session]:
  - Daniels, D.J. (ed.) (2004). Ground Penetrating Radar, 2nd ed. IET. doi:10.1049/PBRA015E.
  - Annan, A.P. (2009). Electromagnetic principles of ground penetrating radar. In Jol, H.M. (ed.), Ground Penetrating Radar: Theory and Applications, Elsevier, pp. 3-40. doi:10.1016/B978-0-444-53348-7.00001-6.
  - Both state that metal targets give r ≈ −1 (sign opposite to an air-void reflection), and that plastic pipes or air voids in soil give the opposite sign to metal.

### Inferences
- **[I]** The literature supports polarity as a *useful but unreliable* feature. A detector trained on voids (r > 0) and applied to bone (r < 0) will meet the opposite sign on the leading lobe. It will also meet a different tuning regime (§1) and a different base-echo strength (§5). These are three distinct shift mechanisms that should be ablated separately in gprMax:
  - Hold the void's geometry and ε fixed but flip the sign, using a host whose ε lets you mirror |r|.
  - Match the void's intra-target travel time.
  - Remove the lens effect with a slab instead of a cylinder.
- **[I] Sign convention to adopt in the code.** Take r = (√ε_host − √ε_target)/(√ε_host + √ε_target). This gives a PEC r = −1, the same sign as a high-ε target, which makes a PEC reference plate in gprMax an exact anchor for the "bone-like" sign.

### Gaps
- No peer-reviewed study was found that uses polarity as an explicit ML classifier feature for voids versus high-ε objects. Only rule-based use turned up, in tunnel NDT and glaciology. Landmine and rebar-versus-void polarity literature (e.g., IEEE TGRS) was not reached within the search budget.

---

## 5. Scattering physics of dielectric cylinders: lens/focusing, base echo stronger than top, creeping waves

### Takeaway
A high-contrast dielectric cylinder acts as a cylindrical lens. When the relative index n = √(ε_t/ε_h) approaches 2, the paraxial focus lands on the rear (base) surface. The base reflection, plus the field concentrated there ("photonic jet"), is then strongly amplified and can exceed the top echo. A void (n < 1) is a diverging lens, so its base echo is weak. This asymmetry is physical and is not a picking artefact. Picking must therefore key on the **earliest** significant arrival, not the largest.

### Cited Findings
- Photonic jets (narrow, high-intensity focal beams on the shadow side of dielectric cylinders comparable to the wavelength) were observed directly at **microwave** frequencies with 2D field mapping. Backscatter from small objects placed inside the jet was strongly enhanced [V] - Zhao, L. & Ong, C.K. (2009). Direct observation of photonic jets and corresponding backscattering enhancement at microwave frequencies. J. Appl. Phys. 105, 123512, doi:10.1063/1.3151706 [DOI V; journal, volume and article number K] - [arXiv:0903.1693](https://arxiv.org/abs/0903.1693).
- Chen, Taflove & Backman (2004) first reported photonic nanojets from circular dielectric cylinders using FDTD [V that a 2004 report exists; venue uncertain] - [search context: PMC2701736](https://pmc.ncbi.nlm.nih.gov/articles/PMC2701736). The commonly cited Optics Express 12(7), 1214-1220 (2004) reference is "Photonic nanojet enhancement of backscattering of light by nanoparticles: a potential novel visible-light ultramicroscopy technique" [**K; the search snippet was ambiguous about the title, so verify**]. Heifetz, A., Kong, S.-C., Sahakian, A.V., Taflove, A. & Backman, V. (2009). Photonic nanojets. J. Comput. Theor. Nanosci. 6(9), 1979-1992 [K] is the standard review.
- Curved cylinder geometry causes repeated internal reflections at the cylinder boundary (shown for tree-trunk GPR) [V] - [Tosti et al. 2019, IEEE TGRS, tree-trunk health monitoring (UWL repository)](https://repository.uwl.ac.uk/id/eprint/6122/1/Tosti_Iraklis_Lantini_Alani_TGRS_IEEE_2019_Health_monitoring_of_tree-trunks_using_ground_penetrating_radar.pdf).
- Hyperbola-fitting methods use only arrival times, not amplitudes, so they carry no information about top/base amplitude asymmetry. A radius-aware model improves estimates of host ε and depth [V] - [Northumbria: Hyperbola Fitting Revised](https://nrl.northumbria.ac.uk/49854/1/Hyperbola_Fitting_Revised.pdf).
- Analytic 2D cylinder scattering (eigenfunction / "Mie" series in Bessel and Hankel functions) for TM and TE plane-wave incidence [K]:
  - Balanis, C.A. (2012). Advanced Engineering Electromagnetics, 2nd ed., Wiley, ch. 11.
  - Bohren, C.F. & Huffman, D.R. (1983). Absorption and Scattering of Light by Small Particles, Wiley, ch. 8, "infinite cylinder".
- Ball/cylinder lens paraxial optics [K, textbook, e.g., Hecht, Optics]: the back focal distance from the centre of a cylinder or sphere of radius R and relative index n is f = nR / (2(n − 1)). So f = R (focus on the rear surface) when n = 2, the focus falls *inside* the cylinder for n > 2, and there is no real focus for n < 1.

### Inferences
- **[I] Applying this to the project's geometry:**
  - Bone ε ≈ 20-25 in a host of ε ≈ 5-7 gives n ≈ 1.7-2.2, which puts the focus at or just inside the base. This explains the observed base echo of more than 2× the top echo.
  - The base reflection inside bone goes from high to low ε, so r_base > 0, opposite to r_top < 0. It is also multiplied by the transmission factors T_down·T_up = (1 + r_top)(1 − r_top) = 1 − r_top² and then focused.
  - A void with n ≈ 0.4 defocuses, so its base echo is weak and its top dominates.
  - The sign sequence (−, +, …) for bone versus (+, −weak, …) for void is therefore expected, as is the amplitude asymmetry.
- **[I] A gprMax sanity check.** Compare the base/top amplitude ratio for a cylinder against an equal-thickness *slab*, which has no lens effect, across n = 1.2-3. The ratio should peak near n ≈ 2 for the cylinder and not for the slab. A 1D transfer-matrix code gives the slab baseline analytically.
- **[I] Late arrivals.** Creeping waves travel around the cylinder (surface diffraction) and arrive later than the specular base echo, after an extra path ≈ πR at roughly host velocity for the external creeping mode. Gate them out by time: they should not affect a top-reflection pick that uses an earliest-arrival rule.
- **[I] An analytic reference.** For a circular cylinder, a 2D Mie-series code (scipy.special jv/hankel1, sum to |n| ≈ k_t·R + 10, multiply by the source spectrum, inverse FFT) gives exact backscattered time traces. Use it as an independent check of the gprMax top/base sign and timing, without grid dispersion.

### Gaps
- No GPR-specific peer-reviewed paper was found that documents "base echo stronger than top" for high-ε buried cylinders. The supporting evidence comes from microwave photonic-jet physics and textbook lens optics, so this connection is an [I]-level synthesis.
- The exact citation of Chen, Taflove & Backman (2004) is unverified.

---

## 6. Robust first-arrival / top-reflection picking algorithms and their GPR use

### Takeaway
Standard pickers are STA/LTA, AIC (Maeda, or the Zhang et al. two-step wavelet-AIC), kurtosis and energy ratio, matched filtering, and neural networks. They are well established in seismology and partly adopted for crosshole GPR first breaks. For reflection "top" picking on a null-subtracted scattered trace, the most robust rule is an **onset** detector (AIC or energy ratio on the envelope) followed by **the first local envelope maximum after the onset**. Do not use the global maximum. The project's "first envelope peak above 20% of max" is a reasonable heuristic, but it remains tied to the max and so is vulnerable to focusing.

### Cited Findings
- STA/LTA is the ratio of short- to long-window energy averages. On noise-free seismograms, the maximum of its derivative lies close to the first arrival [V] - [Wikipedia: First break picking](https://en.wikipedia.org/wiki/First_break_picking).
- Khalaf et al. (2018) list STA/LTA and autoregressive AIC as the standard pickers and propose a multi-window kurtosis+AIC picker for near-surface seismic [V] - [HAL](https://hal.sorbonne-universite.fr/hal-01909350/file/Khalaf%20etal%20%282018%29_accepted%20article_sans%20marque.pdf).
- A crosshole GPR study proposes assisted travel-time picking schemes using AIC and the continuous wavelet transform [V, title/keywords] - [Bohrium record](https://www.bohrium.com/paper-details/assisted-traveltime-picking-of-crosshole-gpr-data/811845721849331712-74).
- A back-propagation neural network picked cross-borehole GPR first breaks comparably to hand picking on large datasets [V] - [U. Arizona](https://experts.arizona.edu/en/publications/a-back-propagation-neural-network-for-identifying-first-break-tim/).
- Glacier GPR autopickers select reflections by peak amplitude, travel time and polarity [V, abstract] - [IEEE 8441636](https://ieeexplore.ieee.org/abstract/document/8441636).
- Classic picker references [K, not verified this session]:
  - Allen, R.V. (1978). Automatic earthquake recognition and timing from single traces. BSSA 68(5), 1521-1532.
  - Maeda, N. (1985). A method for reading and checking phase times in autoprocessing system of seismic wave data. Zisin 38, 365-379. Gives the direct AIC formula AIC(k) = k·log var(x[1..k]) + (N−k−1)·log var(x[k+1..N]).
  - Zhang, H., Thurber, C. & Rowe, C. (2003). Automatic P-wave arrival detection and picking with multiscale wavelet analysis for single-component recordings. BSSA 93(5), 1904-1912. doi:10.1785/0120020241.
  - Saragiotis, C.D., Hadjileontiadis, L.J. & Panas, S.M. (2002). PAI-S/K: a robust automatic seismic P phase arrival identification scheme. IEEE TGRS 40(6), 1395-1404. A kurtosis/skewness picker.
  - Sakoe, H. & Chiba, S. (1978). Dynamic programming algorithm optimization for spoken word recognition. IEEE Trans. ASSP 26(1), 43-49. Dynamic time warping (DTW), usable for trace-to-reference alignment.

### Inferences
- **[I] Recommended top-reflection picker for the project** (pure numpy/scipy):
  1. e(t) = |hilbert(s)|, with s the scattered apex trace (target minus null).
  2. Onset t0: run Maeda-AIC on s over a window from the expected direct-wave end to the envelope global max. On noisy digitised data use an energy-ratio ER(t) = Σ_{t}^{t+L} s² / Σ_{t−L}^{t} s² with L ≈ one wavelet period (2.5 ns at 400 MHz), and take argmax.
  3. Candidate peaks: scipy.signal.find_peaks(e, prominence=…) restricted to t ≥ t0.
  4. Top pick = first peak whose amplitude exceeds max(k_noise·σ_noise, α·e(t0 + T)), where σ_noise is measured before t0. On synthetics this decouples the threshold from the (possibly focused) global max. Keep the 20%-of-max rule only as a fallback.
  5. Hyperbola consistency: repeat on the ±N traces around the apex. Require the pick to lie on the earliest hyperbola branch, fitted with t(x) = (2/v)·√(z² + (x − x0)²), and to share the same sign across traces. Use the median vote for polarity.
  6. Gate a window of [t_pick − T/2, t_pick + T/2] and apply the §2 and §3 estimators within it.
- **[I]** DTW or cross-correlation alignment to a void reference is risky when the two signals are in different tuning regimes (§1). Align on the AIC onset instead of the correlation peak.
- **[I] Noisy digitised B-scans.**
  - Pre-filter with a zero-phase bandpass (sosfiltfilt) around the antenna centre frequency.
  - Remove the background by mean-trace subtraction, which approximates the null scene. This also removes any target component common to all traces, so restrict the mean to traces away from the hyperbola.
  - Digitising raster wiggle plots loses the absolute sign if the plot's fill convention is unknown, so record each figure's polarity convention.

### Gaps
- No peer-reviewed benchmark comparing STA/LTA, AIC and kurtosis pickers on GPR *reflection* (as opposed to crosshole first-break) data was found.

---

## 7. Wavelet estimation, source-wavelet effects and polarity conventions

### Takeaway
Apparent polarity is defined only relative to a reference wavelet recorded through the same system: the same antenna orientation, coupling, near-field condition and, in simulation, the same 2D/3D geometry. Swapping Tx and Rx orientation flips the sign. Antenna-ground coupling and near-field effects change the wavelet's phase. 2D FDTD line sources radiate a phase-rotated, roughly half-derivative waveform relative to the 3D case. The defensible practice is to calibrate the sign empirically, against the direct wave or a known-sign reflector, rather than assume a zero-phase Ricker.

### Cited Findings
- The EGU21 analysis recommends comparing reflections with the direct wavelet to judge phase and polarity, and notes that not all antennas record it [V] - [EGU21-9234](https://meetingorganizer.copernicus.org/EGU21/EGU21-9234.html).
- Bradford & Deeds (2006) show TE and TM AVO curves differ significantly, so the polarisation (antenna orientation relative to target strike) changes reflection amplitude and, near Brewster-type angles, sign [V] - [OSTI](https://www.osti.gov/servlets/purl/839383).
- Tsoflias & Hoch (2006) exploit phase differences between orthogonal polarisations, which shows that the recorded phase depends on antenna orientation relative to the target [V] - [GRL PDF](https://kuscholarworks.ku.edu/bitstream/1808/17121/1/Tsoflias_GRL_33(20)L20401.pdf).
- Deterministic GPR deconvolution often uses the air-transmitted source wavelet as the operator [V, snippet].
- Sparse blind deconvolution estimates the wavelet from the data with a Wiener update [V] - [Jazayeri et al. 2019](https://digitalcommons.usf.edu/geo_facpub/2202).
- [K, not verified this session]:
  - Radiation from an electric dipole on a ground interface, and ground-coupling effects on the radiated pulse: Annan in Jol (2009), ch. 1 (doi above).
  - The gprMax documentation defines its built-in waveforms ("ricker", "gaussian", "gaussiandot", "gaussiandotnorm", etc.) with specific sign and normalisation conventions. Its "ricker" is the negated, normalised second derivative of a Gaussian. Warren, C., Giannopoulos, A. & Giannakis, I. (2016). gprMax: Open source software to simulate electromagnetic wave propagation for Ground Penetrating Radar. Computer Physics Communications 209, 163-170. doi:10.1016/j.cpc.2016.08.020.
  - The 2D Green's function for the wave equation (a line source) gives a far-field time signature equal to the source time function convolved with a t^(−1/2) kernel. This is a half-integration, a 45° phase shift that adds √(1/ω) amplitude shaping, relative to 3D point-source radiation. Standard 2D-to-3D correction (e.g., Bleistein's 2.5D formulations).

### Inferences
- **[I] Calibration protocol for gprMax.** Run three reference scenes with the same antenna, source waveform, host and depth:
  - a PEC plate, r = −1 (bone-like sign);
  - a host-over-air half-space or a thick air slab, r > 0 (void-like sign);
  - the null scene.
  
  From the reflection, gate the reference wavelets w₋ and w₊ (= −w₋ up to amplitude). Read every target polarity against w₋ with the §2 phase-rotation estimator. This cancels the gprMax waveform sign, the half-derivative of the 2D line source and the receiver component convention at once.
- **[I] Why the void reference misleads for bone.** Because the 10 cm void is in the Widess regime (§1), its response approximates dw/dt rather than w. Using it as the reference builds a ~90° rotation into every comparison. **Replace it with a thick-void or planar-interface reference**, and keep the 10 cm void only as a test target.
- **[I] Literature B-scans.** Each published figure carries undocumented choices: wavelet phase, gain, dewow, and sometimes migration. Report polarity only relative to an identifiable reference event in the *same* figure (direct/ground wave, the air-ground surface, or a metallic object). Flag figures with no such event as "polarity-unreferenced".

### Gaps
- The exact sign and normalisation of each gprMax waveform should be read from the installed gprMax version's documentation or source; this was not fetched in this session.
- No GPR paper was retrieved that quantifies the phase change between antenna near-field and far-field for discrete targets at 400 MHz.
