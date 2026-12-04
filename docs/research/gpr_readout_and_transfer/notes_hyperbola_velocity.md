# Velocity, depth and radius from GPR diffraction hyperbolas: methods and bias

Scope: 2D B-scans of small cylinders (10 cm diameter, 10-20 cm deep, dry sand eps 4 and limestone eps 8.4, bistatic 4 cm offset, 400/800 MHz in gprMax). Current pipeline: half-max envelope first-arrival pick plus least-squares fit of the bistatic cylinder curve, which overestimates v by 10-17%.

Research note: MDPI, ResearchGate and the Kiel repository returned HTTP 403 to automated fetches in this session. Several findings below therefore come from search-engine abstracts or snippets rather than full text, and are marked "(abstract/snippet)". Bibliographic details marked "[verify]" come from search metadata or the researcher's background knowledge and should be checked against the DOI before going into the references file.

## 1. Known sources of bias in hyperbola fitting (pick method, radius, antenna offset, t0, wavelet change, geometry)

### Takeaway
The best-documented biases are (a) ignoring the tx-rx offset, which shortens the modelled path and so **overestimates velocity** (Lai/PolyU group), and (b) the interaction between pick phase and radius/offset. Wunderlich et al. (2022) show with modelling that picking the **first break** gives a biased velocity unless the exact radius and offset are known, while picking the **first maximum** (a later phase) recovers the correct velocity when radius and offset are modelled. Their practical advice is to pick a later phase rather than the onset. The user's half-max envelope onset is a first-break-type pick, which fits the observed overestimate. I found no published, full-text quantitative breakdown of envelope-vs-peak-vs-zero-crossing bias in % in this session.

### Cited Findings
- Wunderlich, T., Wilken, D., et al. (2022), "Hyperbola Detection with RetinaNet and Comparison of Hyperbola Fitting Methods in GPR Data from an Archaeological Site," *Remote Sensing* 14(15):3665, DOI 10.3390/rs14153665 [author list beyond first author: verify]. Modelling result (abstract/snippet): when the correct radius and antenna offset are neglected, picking the first break gives a biased velocity. When the correct radius and offset are included, picking the **first maximum** gives the correct velocity. - [Source](https://doi.org/10.3390/rs14153665); [PDF mirror](https://macau.uni-kiel.de/servlets/MCRFileNodeServlet/macau_derivate_00004053/remotesensing-14-03665.pdf)
- Same paper: when the object radius and exact offset are unknown, it is advantageous to pick a **later phase, not the first break**, to get a more accurate velocity. The authors also note that manually determined velocities would change if radius and offset were taken into account (abstract/snippet). - [Source](https://www.researchgate.net/publication/362388307_Hyperbola_Detection_with_RetinaNet_and_Comparison_of_Hyperbola_Fitting_Methods_in_GPR_Data_from_an_Archaeological_Site)
- Lai/PolyU group, "Correction of multi-frequency GPR wave velocity with distorted hyperbolic reflections from GPR surveys of underground utilities," *Tunnelling and Underground Space Technology* (≈2018) [authors/volume: verify; likely Lai, W.W.L., Chang, R.K.W., Sham, J.F.C.]. The point-source (zero-offset) model ignores tx-rx separation, which leads to inaccurate velocity for common-offset antennas, especially when **antenna separation and target cover depth are of comparable magnitude**. The shortened flight path causes **over-estimation of v and under-estimation of eps'** (abstract). - [Source](https://www.sciencedirect.com/science/article/abs/pii/S0886779817305515)
- Same group: velocity error also depends on the **oblique angle** between the traverse and a linear object, defined relative to the perpendicular traverse in a common-offset setting. - [Source](https://research.polyu.edu.hk/en/publications/correction-of-gpr-wave-velocity-at-different-oblique-angles-betwe/)
- GSSI vendor guidance: migration (and hence hyperbola-shape velocity) is only accurate if the scan crosses the target **perpendicularly**. - [GSSI Utility Locating Handbook](https://www.geophysical.com/wp-content/uploads/2021/07/MN72615B-Utility-Locating-Handbook.pdf)
- Common-offset GPR inversion: stacking/NMO velocities differ significantly from true velocity when antenna offset is comparable to reflector depth. - [Source](https://www.researchgate.net/publication/262980200_Velocity_analysis_from_common_offset_GPR_data_inversion_Theory_and_application_to_synthetic_and_real_data)
- Ristic, A.V., Petrovacki, D., Govedarica, M. (2009), "A new method to simultaneously estimate the radius of a cylindrical object and the wave propagation velocity from GPR data," *Computers & Geosciences* 35(8):1620-1630, DOI 10.1016/j.cageo.2009.01.003. Joint nonlinear least-squares fit of v and radius. A secondary source reports estimation errors **up to ~10%** for both. Radius and velocity both shape the hyperbola, so ignoring radius biases v. - [Source](https://www.researchgate.net/publication/223552712_A_new_method_to_simultaneously_estimate_the_radius_of_a_cylindrical_object_and_the_wave_propagation_velocity_from_GPR_data)
- "Unified optimization-based analysis of GPR hyperbolic fitting models" (*Tunnelling and Underground Space Technology*, 2024) [authors/DOI: verify]. Fitting-model performance varies with **target radius, antenna separation and relative permittivity** (abstract). - [Source](https://www.sciencedirect.com/science/article/abs/pii/S0886779824000518)
- Smartphone handheld GPR in concrete (*Heliyon*, 2024): hyperbolic fitting that explicitly includes inter-antenna distance gives millimetre-level depth accuracy. - [Source](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11466670/)
- Near-field effects at shallow depth in depth ranging of buried objects are studied in Cham et al. (2023), *Advances in Civil Engineering*, DOI 10.1155/2023/6865847. This is relevant because the user's targets are within about 1-2 wavelengths of the antennas. - [Source](https://onlinelibrary.wiley.com/doi/10.1155/2023/6865847)

### Inferences
- The user's fit already includes the 4 cm offset and (presumably) the radius, so the remaining 10-17% overestimate most likely comes from the **pick**, not the geometry model. This is consistent with Wunderlich et al. A threshold on the envelope (half-max) acts like a first-break pick. Along the limbs the reflected wavelet loses amplitude and changes shape (antenna pattern, obliquity, reflection-coefficient angle dependence, cylinder creeping-wave interference). A fixed fraction of the *local* max then lands at a different phase than at the apex. If the limb picks are relatively **late at the apex** or **early on the limbs**, the hyperbola looks flatter, which means a faster v.
- A large fractional bias is expected for this geometry. At 10-20 cm depth with a 10 cm cylinder, the sand wavelength (~37 cm at 400 MHz, ~19 cm at 800 MHz) is comparable to the depth. The pulse length is therefore a large fraction of the apex-to-limb moveout, so a phase drift of a fraction of a period becomes a large velocity error. This is the "offset/depth comparable" regime flagged by the Lai group.
- Time-zero: the user fits t0 freely. A free t0 trades off strongly against v and depth for short, shallow hyperbolas, so small systematic limb-pick drift can be absorbed as a t0/v trade rather than a misfit. Fixing t0 from the direct wave, or from an independent gprMax source-time calibration, should reduce the variance of v.
- 2D vs 3D: gprMax 2D simulates an infinite line source and an infinite cylinder. The far-field 2D Green's function carries a pi/4 phase shift and a different amplitude decay than 3D, so wavelet shape differs from 3D or real data. Picks tuned on 2D synthetics may not transfer. (Standard 2D/3D FDTD knowledge, not sourced in this session.)

### Gaps
- No full-text quantitative table (e.g., "% v error for first-break vs first-peak vs zero-crossing vs envelope at depth/wavelength X") was retrievable. The Wunderlich et al. (2022) modelling section likely has numbers, but MDPI and the mirror were blocked (403).
- The magnitude of radius-neglect bias as a function of r/depth was not retrieved in quantitative form. Ristic et al. 2009 and the 2024 TUST "unified" paper are the places to look.

## 2. Migration-based velocity analysis (diffraction focusing, constant-velocity migration scans, focusing measures)

### Takeaway
The standard practical alternative to curve fitting is to migrate the B-scan (or the separated diffractions) over a range of constant velocities and pick the velocity that maximizes a focusing measure. Common measures are the varimax norm, kurtosis (Fomel 2003, seismic), negative entropy (De Vries & Berkhout 1984), energy/amplitude, and diffraction semblance. These methods use the whole waveform, not a single pick, so they are much less sensitive to phase-pick drift along the limb. Varimax and negative entropy are the most common in recent GPR work.

### Cited Findings
- Snow/firn radar velocity from diffraction focusing (*The Cryosphere* 11:2997-3009, 2017, DOI 10.5194/tc-11-2997-2017 [authors: verify]). Diffractions are isolated by **plane-wave-destruction (PWD) filtering**, and the optimal migration velocity is chosen by maximizing the **varimax norm** of the migrated image. A synthetic test shows the varimax peak at the true velocity (0.24 m/ns). - [Source](https://tc.copernicus.org/articles/11/2997/2017/tc-11-2997-2017.pdf)
- Kurtosis maximization as a focusing attribute comes from seismic work by Fomel (2003) (cited in GPR focusing papers). Negative entropy as a focusing metric is attributed to De Vries & Berkhout (1984). - [Delf et al. / glacier focusing](https://gfzpublic.gfz.de/rest/items/item_5009292_2/component/file_5009938/content); [Adaptive focusing RS 2022](https://doi.org/10.3390/rs14112547)
- Delf, R., et al. (2022), "Reanalysis of Polythermal Glacier Thermal Structure Using Radar Diffraction Focusing," *JGR: Earth Surface* [volume/DOI: verify]. Reports that **negative entropy gives an improved focusing metric** and is **less susceptible to multiple interfering events** than alternatives. - [Source](https://blogs.ed.ac.uk/curtis/wp-content/uploads/sites/931/2022/02/Delf_etal_GlacierRadarDiffractionFocusing_JGR_2022.pdf)
- "A New Approach for Adaptive GPR Diffraction Focusing," *Remote Sensing* 14(11):2547 (2022), DOI 10.3390/rs14112547 [authors: verify]. Builds velocity fields from focusing metrics. Notes that conventional constant-velocity migration scans need the interpreter to visually choose the best-migrated hyperbola, which motivates automatic metrics. - [Source](https://doi.org/10.3390/rs14112547)
- Lunar Penetrating Radar (Yutu-2): "Velocity Analysis Using Separated Diffractions," *Remote Sensing* 13(7):1387 (2021). The varimax norm is a good focusing measure for separated diffractions. - [Source](https://www.mdpi.com/2072-4292/13/7/1387)
- Liu, Irving & Holliger (UNIL), weighted diffraction-based migration velocity analysis for common-offset GPR [year/journal: verify; likely *Geophysics*]. Uses **diffraction semblance** as the focusing measure and weights it to sharpen velocity resolution. States that migration focusing analysis is the most common diffraction-based velocity method for common-offset GPR. - [Source](https://serval.unil.ch/resource/serval:BIB_877BE358D15C.P001/REF)
- Related UNIL work combines large-scale diffraction-based velocity estimation with reflection-based fine-scale refinement. It separates diffractions and migrates them, and cites Schmelzbach et al. (2012) for impedance inversion. - [Source](https://serval.unil.ch/resource/serval:BIB_7FA6A4D27A34.P001/REF)
- Dong, Z., et al. (2022), "3D migration depth focus velocity analysis of hand-held ground penetrating radar," *Geosciences* 12(4):178 [DOI likely 10.3390/geosciences12040178, verify]. 3D diffraction-stacking migration at multiple velocities; the velocity minimizing an objective function gives accurate target position and depth. - [Source](https://doaj.org/article/335baa3b41ba4c3d9aedf2d01d85ab05); [PDF](https://repository.uwl.ac.uk/id/eprint/8978/1/Dong_et_al._2022_geosciences_3D_migration_depth_focus_velocity_analysis_of_hand-held_ground_penetrating_radar.pdf)
- Yuan et al. (EGU 2018 abstract): diffraction separation from surface GPR, then migration-velocity picking from the diffractions, compared with cross-hole velocity images. - [Source](https://meetingorganizer.copernicus.org/EGU2018/EGU2018-8594.pdf?pdf)
- Sava, Biondi & Etgen (Stanford SEP report, 2004): diffraction-focusing wave-equation MVA applied to seismic and GPR. Diffraction focusing is the only practical velocity option for some zero-offset GPR datasets. - [Source](https://sepwww.stanford.edu/data/media/public/docs/sep118/paper_html/node61.html)
- A 2026 TBM-ahead diffraction-centric GPR inversion paper uses profile entropy only as an *auxiliary* velocity criterion, because F-K migration assumes a single velocity. - [Source](https://www.sciencedirect.com/science/article/pii/S1093968726031816)
- GPRPy implements a **hyperbola-stacking** velocity analysis over a vmin-vmax range and reads antenna separation from the header (`antsep`). - [GPRPy source](https://github.com/NSGeophysics/GPRPy/blob/master/gprpy/gprpy.py)

### Inferences
- For the user's homogeneous single-target synthetics, a **constant-velocity Kirchhoff / diffraction-stack scan** is cheap to implement in Python and does not need picks. It should use the exact bistatic travel time, sqrt((x-xs)^2+z^2)+sqrt((x-xr)^2+z^2), summed over the full waveform or the analytic-signal envelope. The measure can be the varimax norm sum(a^4)/(sum(a^2))^2 or negative entropy. This directly targets the limb-drift problem.
- A caveat for a finite cylinder: a point-diffractor migration operator focuses the reflection from the top of the cylinder, not the centre. The focus depth then equals centre depth minus r. Velocity focusing is still correct to first order if r is small relative to depth, but at r/z = 0.25-0.5 (the user's case) the reflection-point moveout differs from point-diffractor moveout. The operator should use the cylinder travel time (see section 6), or the result should be validated against gprMax truth.
- Focusing measures can be biased by the operator aperture and by migration "smiles". The aperture should be restricted to where the limb is above noise.

### Gaps
- Exact author lists/DOIs for the Cryosphere 2017, RS 2022 adaptive-focusing and Liu/Irving/Holliger papers were not confirmed.
- I found no published quantitative accuracy (velocity % error) for focusing analysis specifically on **sub-wavelength cylinders at sub-metre depth**. No Schmelzbach diffraction-focusing paper, Leckebusch velocity paper or Fisher et al. (1992) paper was surfaced in this session.

## 3. Semblance / velocity spectrum methods on diffraction hyperbolas

### Takeaway
Diffraction semblance (coherence along trial hyperbolas, by analogy with CMP semblance) is used both as a velocity spectrum and as a focusing measure. The UNIL group introduced a weighted version for better resolution. Semblance is faster but less precise than careful hyperbola fitting or CMP analysis.

### Cited Findings
- Weighted diffraction semblance for common-offset GPR velocity (Liu, Irving, Holliger, UNIL). - [Source](https://serval.unil.ch/resource/serval:BIB_877BE358D15C.P001/REF)
- An abstract surfaced alongside Mertens et al. reports that CMP data may give more accurate and precise velocities than hyperbola fitting under some field conditions, and that **semblance analysis is faster but less precise**. It could not be confirmed which paper this comes from. - [Source](https://www.researchgate.net/publication/282463990_Automated_Detection_of_Reflection_Hyperbolas_in_Complex_GPR_Images_With_No_A_Priori_Knowledge_on_the_Medium)
- GPRPy hyperbola stacking (a semblance-like velocity scan). - [Source](https://github.com/NSGeophysics/GPRPy/blob/master/gprpy/gprpy.py)

### Inferences
- A (v, z) semblance map over a window of ±half a period around the trial curve avoids single-sample picks. It is equivalent to a focusing scan and is a natural second estimator to compare against the curve fit.

### Gaps
- Quantitative semblance accuracy for small cylinders was not found.

## 4. Detection/parameter-estimation algorithms (Hough, RANSAC, C3, template, deep learning)

### Takeaway
Most detection algorithms (Hough, C3, Canny + fit, RetinaNet/YOLO + fit) locate hyperbolas and then do a geometric fit to picked points, so they inherit the same pick bias. In an independent archaeological comparison of 10 fitting approaches (Wunderlich et al. 2022), threshold + **C3 clustering + simple hyperbola fit** was best, with a mean velocity difference of **0.021 m/ns** from manual determination. Deep-learning papers mostly report detection metrics rather than velocity accuracy.

### Cited Findings
- Dou, Q., Wei, L., Magee, D.R., Cohn, A.G. (2017), "Real-Time Hyperbola Recognition and Fitting in GPR Data," *IEEE TGRS* 55(1):51-62 [pages: verify], DOI 10.1109/TGRS.2016.2592679. Pipeline: **column-connection clustering (C3)** for regions of interest, a two-feature ML classifier, then an **orthogonal-distance hyperbola fit**. The authors argue this fit is more robust and accurate than algebraic fitting and handles distorted and one-legged hyperbolas. - [Source/PDF](https://eprints.whiterose.ac.uk/102528/1/hyperbola_fitting_final.pdf)
- Wunderlich et al. (2022): RetinaNet detection (AP 0.58) followed by comparison of **10 hyperbola-fitting approaches**. Threshold + C3 + simple fit was best, with mean velocity error **0.021 m/ns** vs manual. A follow-up conference paper reports that RetinaNet detected about half of the hyperbolas on new sites and that image aspect ratio is crucial. - [Source](https://doi.org/10.3390/rs14153665); [Follow-up](https://macau.uni-kiel.de/receive/macau_mods_00003530)
- Mertens, L., Persico, R., Matera, L., Lambot, S. (2016), "Automated Detection of Reflection Hyperbolas in Complex GPR Images With No A Priori Knowledge on the Medium," *IEEE TGRS* 54(1):580-596 [DOI likely 10.1109/TGRS.2015.2462727, verify]. Canny edge points, analytic hyperbola fit, and acceptance criteria calibrated to human recognition. A secondary source reports **20% false and 28% missed** fits. - [Source](https://www.researchgate.net/publication/282463990_Automated_Detection_of_Reflection_Hyperbolas_in_Complex_GPR_Images_With_No_A_Priori_Knowledge_on_the_Medium)
- A later archaeological study (Goting, Germany; *Remote Sensing* 16(21):4080, 2024) used automated hyperbola velocity extraction with only a 0.05-0.15 m/ns plausibility filter as QC. - [Source](https://www.mdpi.com/2072-4292/16/21/4080)
- Modular hyperbolic feature detection plus quantitative parameter inversion of pipelines: *Remote Sensing* 15(8):2114 (2023). - [Source](https://www.mdpi.com/2072-4292/15/8/2114)
- Numerical comparison of a physical (fitting) method and ML methods for utility characterization: *Remote Sensing* 14(4):1047 (2022), DOI 10.3390/rs14041047. - [Source](https://doi.org/10.3390/rs14041047)
- Data-driven surrogate (modified MLP) and Gaussian-process regression trained on **gprMax** B-scans, with hyperbola curvature and depth as inputs, to estimate buried object size: *Scientific Reports* (2023), DOI 10.1038/s41598-023-32925-6 [verify]. - [Source](https://www.nature.com/articles/s41598-023-32925-6)
- Deep-learning permittivity inversion (CNN + Bi-LSTM + attention) trained on FDTD-simulated traces for RIMFAX data (*Astronomical Journal*, IOP). - [Source](https://iopscience.iop.org/article/10.3847/1538-3881/ae30e5)
- Iterative geometric clustering for buried-pipe localization. - [Source](https://www.researchgate.net/publication/257512829_Buried_pipe_localization_using_an_iterative_geometric_clustering_on_GPR_data)

### Inferences
- For the user's clean synthetic data, detection is not the bottleneck. The C3/Hough/DL literature matters mainly for real-data transfer. Whatever the detector, velocity accuracy depends on what is fitted (picks vs waveform).
- A DL regressor trained on gprMax would learn the "correct" phase implicitly, but it inherits the 2D-vs-3D wavelet mismatch when transferred to field data.

### Gaps
- No RANSAC- or generalized-Radon-specific GPR velocity accuracy numbers were retrieved. No YOLO + fit or physics-informed network with velocity error % was confirmed in this session.

## 5. How to pick to minimize bias (first break, peak, zero crossing, cross-correlation)

### Takeaway
Published evidence (Wunderlich et al. 2022) favours a **consistent later phase (first maximum / peak)** over first-break or onset picks, especially when radius or offset are uncertain. A threshold-on-envelope onset is the type of pick shown to be biased.

### Cited Findings
- First break gives biased v when radius/offset are neglected. First maximum gives correct v with the correct radius/offset. Picking a later phase is recommended when they are unknown. - [Wunderlich et al. 2022](https://doi.org/10.3390/rs14153665)
- Dou et al. (2017) use orthogonal-distance fitting, robust to partial or distorted limbs, which reduces the influence of outlying limb picks. - [Source](https://eprints.whiterose.ac.uk/102528/1/hyperbola_fitting_final.pdf)

### Inferences (recommended, to be validated on the user's gprMax truth)
1. **Phase-consistent picking:** pick the same signed peak or zero crossing (of the raw trace, not the envelope) in every trace, tracked from the apex outward with a ±T/4 search window.
2. **Cross-correlation with the apex wavelet:** take the apex trace's windowed wavelet as a template. Cross-correlate each trace (ideally with a phase-invariant version, i.e. max of |analytic xcorr|, plus a local phase check), then refine sub-sample with parabolic interpolation. Shape change along the limbs then shifts the correlation peak much less than it shifts an amplitude threshold.
3. **Envelope peak (not half-max)** is amplitude-normalization-independent but still sensitive to pulse broadening. A half-max threshold relative to each trace's own max is especially sensitive to wavelet shape change.
4. **Weighting/aperture:** down-weight far-limb picks (low SNR, larger shape change) or restrict the fit to an aperture where the reflection angle is below ~30-40 deg.
5. **Fix t0** from the direct wave or source-wavelet delay in gprMax rather than fitting it freely.

### Gaps
- No published quantitative comparison of cross-correlation picking vs peak vs envelope for GPR hyperbola velocity was retrieved.

## 6. Corrections for target radius, antenna offset, wide-angle effects; formulas

### Takeaway
Use the exact bistatic finite-radius travel-time model, and pick a phase that is consistent with it. Joint fitting of v and r is possible (Ristic et al. 2009, errors up to ~10%), but r and v trade off. In simulation r is known and should be fixed.

### Cited Findings
- Joint v + radius NLLS fit with ~10% error. - [Ristic et al. 2009](https://www.researchgate.net/publication/223552712_A_new_method_to_simultaneously_estimate_the_radius_of_a_cylindrical_object_and_the_wave_propagation_velocity_from_GPR_data)
- Zero-offset approximation overestimates v when offset is comparable to depth. - [Lai group](https://www.sciencedirect.com/science/article/abs/pii/S0886779817305515)
- Explicit inter-antenna distance in the fit improves depth accuracy. - [Heliyon 2024](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11466670/)
- Simple zero-offset point model t(x) = 2 sqrt((x-x0)^2 + d^2)/v; fitting the whole curve decouples d and v. - [Source](https://dev.to/mezux/fitting-gpr-hyperbolas-with-scipy-to-get-depth-and-soil-velocity-4mkn) (blog, low authority)

### Inferences (standard geometry, not sourced in this session)
- Zero-offset cylinder (centre depth zc, radius r): t(x) = t0 + (2/v)[sqrt((x-x0)^2 + zc^2) - r].
- Bistatic cylinder with half-offset a (here a = 2 cm), tx at x-a and rx at x+a: the specular point P on the circle minimizes |Tx-P| + |P-Rx|. Solve it numerically, e.g. by 1D minimization over the angle on the circle. A common approximation is t ≈ t0 + (1/v)[sqrt((x-a-x0)^2+zc^2) + sqrt((x+a-x0)^2+zc^2) - 2r]. This is exact at the apex only and slightly wrong on the limbs when r/zc is large, which is the user's case (r/zc 0.25-0.5). The user should check which form their code uses.
- Antenna height h above the surface (not in the user's gprMax setup, where antennas are at the surface) requires refraction at the interface. A straight-ray model then biases v.

### Gaps
- No published closed-form error table vs r/z and offset/z was retrieved.

## 7. Open-source implementations

### Takeaway
GPRPy (Python) offers hyperbola-stacking velocity analysis with antenna separation. Dou et al.'s C3 has a public preprint describing the algorithm. Other packages named in the brief (RGPR, matGPR, readgssi, gprMax tools) were not checked in this session.

### Cited Findings
- GPRPy: open-source GPR processing (Plattner, 2020, *The Leading Edge* [verify]). Includes velocity analysis by hyperbola stacking and an `antsep` header field. - [GitHub source](https://github.com/NSGeophysics/GPRPy/blob/master/gprpy/gprpy.py); [Paper](https://www.researchgate.net/publication/341092502_GPRPy_Open-source_ground-penetrating_radar_processing_and_visualization_software)
- C3 algorithm description (preprint). - [Dou et al.](https://eprints.whiterose.ac.uk/102528/1/hyperbola_fitting_final.pdf)
- Slice-connection clustering (3D extension of C3) for tree roots. - [arXiv 2203.03830](https://arxiv.org/pdf/2203.03830)

### Inferences
- Implementing a bistatic Kirchhoff constant-velocity scan with a varimax/entropy measure in NumPy is probably simpler than adapting GPRPy, and lets the exact gprMax geometry be used.

### Gaps
- RGPR (R, Huber), matGPR (Tzanis), readgssi, and gprMax's own tools were not verified for hyperbola fitting or velocity features.
- Fisher, McMechan & Gorham (1992), Leckebusch, Schmelzbach diffraction focusing, and Yuan/Huisman papers were not surfaced; their exact citations remain to be found.
