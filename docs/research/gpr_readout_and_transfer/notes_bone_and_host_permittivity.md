# Dielectric permittivity of fossil bone and sedimentary hosts, and published GPR surveys of fossils and bones

Scope note. Values are labelled **[M]** = measured in the cited work, **[Q]** = quoted from other literature by the cited work, **[D]** = derived here (velocity to eps via eps = (c/v)^2 with c = 29.98 cm/ns, or a reflection coefficient r = (sqrt(eps_host) - sqrt(eps_target)) / (sqrt(eps_host) + sqrt(eps_target)), the project's sign convention, so r > 0 means a lower-eps target). Where I read the primary PDF myself, the source is marked "(primary PDF read)". Two PDFs were read from the project's own `papers/references/` folder (Schettino et al. 2024; Garilli et al. 2023). Two more were downloaded and read in full (Tinelli et al. 2012; Schneider 2017).

**Attribution correction, important for the project.** The project notes cite "Peredo et al. 2024, Remote Sensing 16, 3858". The paper's authors are **Schettino, A., Ghezzi, A., Collareta, A., Pierantoni, P.P., Tassi, L., Di Celma, C.** (2024). Detection of Vertebrate Skeletons by Ground Penetrating Radars: An Example from the Ica Desert Fossil-Lagerstätte. *Remote Sensing* 16(20), 3858. https://doi.org/10.3390/rs16203858. There is no author named Peredo. The title page of `papers/references/GPR_Vertebrate_Skeleton_Detection_2024.pdf` and Crossref both confirm this - [Crossref](https://api.crossref.org/works/10.3390/rs16203858). The citation should be corrected in `papers/sources.md`, `papers/reading_notes/02_*`, `docs/notes/03_*` and `docs/notes/09_*`. Below it is cited as "Schettino et al. 2024".

---

## Q1. Lab dielectric measurements of bone (fresh and fossil), apatite and the diagenetic minerals, and how porosity, water and Fe/Mn mineralization change eps

### Takeaway
At GPR frequencies, modern bone in ambient-humid condition is a low-loss dielectric with eps about 7.7 to 10.6 (10 MHz to 1 GHz). The one measured mammoth (fossil, not permineralized) sample falls in the same range, near the low end. Dry bone and weathered or porous bone fall well below that. Mixing-model fits put dry bone-mineral grains at eps 3 to 5, and a 60 to 80% weathered bone at about 5 to 3.35. Geological apatite is about 8.3 to 10.5. Fossil bone permittivity is therefore set mainly by what fills the pores. Air or gypsum pushes it down to about 2 to 5, below most hosts. Goethite (about 13 to 14), hematite (about 12 to 19) or Mn oxides (about 60 to 70, quoted) push it up. No published lab measurement of permineralized (Fe/Mn-bearing) fossil bone at GPR frequencies was found.

### Cited Findings

**Modern and fossil bone at GPR frequencies (the only GPR-band bone dataset found)**
- Schneider, B.B. (2017). *GPR Imaging of Prehistoric Animal Bone-beds*. PhD dissertation, University of Kansas, ProQuest 10615261 (primary PDF read) - [KGS PDF](https://www.kgs.ku.edu/Odyssey/Theses/Schneider_Dissertation_2017.pdf)
  - Method: Agilent/Keysight E4991A parallel-plate fixture, 10 MHz to 1 GHz, 701 points. About 1 mm thin sections of 27 bison, 23 cow, 22 elk and 20 deer bones plus 1 mammoth, cored perpendicular to the long axis. Measured at 20 °C and ambient humidity. Stated accuracy is 8 to 15% for eps 5 to 10.
  - **[M]** Across all species, eps ranges from **10.6 to 7.7**, falling with frequency. Loss factor eps'' is **0.23 to 0.77** and tan δ is **0.025 to 0.092**, both rising with frequency. The thesis calls bone "a low-loss dielectric, similar to … silicone rubber or concrete".
  - **[M]** Bison and cow form a high-eps group, and deer and elk a low-eps group (statistically significant). The **mammoth** sample sits between the groups at low frequency and converges with deer/elk at higher frequency. That puts it within one standard deviation of the lower deer/elk values.
  - **[M]** Sample porosity was **22 to 25%**, bulk density **1.95 to 2.23 g/cm³**, water saturation **69 to 74%** and volumetric water content **16 to 18%**. Porosity shows a very weak negative correlation with eps and saturation a weak positive one. Neither explains the difference between species.
  - Mixing models: Topp (volumetric water content) fits the measurements best. CRIM and Hanai-Bruggeman, run with literature apatite values, overestimate. **[D in the thesis]** Back-fitting with CRIM or Hanai-Bruggeman gives **dry bone-mineral grain eps = 3 to 5** (100 to 1000 MHz). The thesis contrasts this with the 9 to 12 published for apatite or hydroxyapatite. Caveat: this is a model inversion, not a direct measurement.
  - Model inputs (Table 4.2): **bone eps 8.5 at 1 GHz and 9 at 500 MHz** (resistivity 10,000 Ωm); **dry sand 3.5** (1000 Ωm); **clay 25** (200 Ωm). Weathered bone: **20% weathered = 7.75, 40% = 6.5, 60% = 5, 80% = 3.35**. These are assumed modelling values derived from the chapter 2 to 3 results, not separate measurements.
- Schneider (2017), Table 2.1 **[Q]** gives earlier literature. This text came from a PDF table whose layout is partly garbled, so the row assignments for the bone entries are uncertain.
  - Singh and Behari (1984): human femur, eps' 24 to 5 at 1 to 70 MHz.
  - Kosterich et al. (1983): fluid-saturated bone, resistivity values.
  - Behari (2009): bovine femur, eps' 8500 to 20 at 10 Hz to 100 MHz.
  - Hoepfner and Case (2002): goat femur measured wet, dry and UV-irradiated at 400 to 1300 MHz by reflection-transmission. The reported ranges include 23 to 19, 25 to 23 and 21 to 15; which number goes with wet or dry is ambiguous in the extracted text.
  - **Church, Webb and Salsman (1988), geological apatite [M in source]**: eps' = **9.65, 8.97, 9.21, 9.64, 9.14, 8.85, 9.39, 9.43** at 300 to 1000 MHz in 100 MHz steps. Full reference: Church, R.H., Webb, W.E., Salsman, J.B. 1988. *Dielectric properties of low-loss minerals*. US Bureau of Mines Report of Investigations 9194, 14 p.
  - Sintered hydroxylapatite: eps' about 12.79 to 14.26 at 45 kHz to 7.3 MHz.
- Schneider, B.B. et al. AGU Fall Meeting 2016 abstract, "GPR for detecting buried animal bones in controlled sandbox experiments" (the conference version of the same work) - [ADS](https://ui.adsabs.harvard.edu/abs/2016AGUFMNS43B1926S)

**Fresh bone (biomedical, tissue-equivalent, saline-wet)**
- Gabriel, C., Gabriel, S., Corthout, E. (1996). The dielectric properties of biological tissues: I. Literature survey. *Phys. Med. Biol.* 41, 2231-2249. Parts II and III follow in the same volume. Covers cortical skull bone from 1 MHz to 20 GHz, among other tissues - [DTIC report](https://apps.dtic.mil/sti/pdfs/ADA303903.pdf); [IFAC compilation](https://niremf.ifac.cnr.it/docs/DIELECTRIC/Report.html)
- **[Q, secondhand]** "Classical values" attributed to Gabriel et al. for ovine bone at 1000 MHz: **eps = 20.58, σ = 0.36 S/m**, quoted in a trabecular-bone modelling paper - [arXiv 1312.2560](https://ar5iv.arxiv.org/html/1312.2560). These look like the **cancellous** bone parameters. The cortical values (lower) could not be retrieved, because the IFAC calculator redirected to a form-only page at webnir.eu.
- Meaney, P.M. et al. (2012). Bone dielectric property variation as a function of mineralization at microwave frequencies. *Int. J. Biomed. Imaging* 2012, 649612. doi:10.1155/2012/649612. Reports a strong correlation of both permittivity and conductivity with bone volume fraction as hydroxyapatite was progressively removed - [PMC3345233](https://pmc.ncbi.nlm.nih.gov/articles/PMC3345233). Exact numbers were not extracted.
- **[M]** Sintered hydroxyapatite ceramic, zero-porosity eps ≈ **17.6 ± 0.7** by a mixing-law extrapolation (Hoepfner thesis, MSU). eps decreases exponentially with porosity, k = k0·exp(−bP) - [MSU ETD](https://d.lib.msu.edu/etd/30338/OBJ/download). The measurement frequency was not verified; it is probably MHz-range or lower.

**Minerals relevant to fossil bone and diagenesis**
- **Fluorapatite [M], 1 MHz**: eps' **10.48 (a-axis), 8.72 (c-axis)** for sample 1 and **10.40 (a), 8.26 (c)** for sample 2. tan δ is 0.0008 to 0.0178, with loss about 10 times higher along c. The orientation average (2a + c)/3 is about 9.8 [D]. Source: Shannon, R.D., Rossman, G.R. (1992). Dielectric constants of apatite, epidote, vesuvianite, and zoisite, and the oxide additivity rule. *Phys. Chem. Minerals* 19(3), 157-165. doi:10.1007/BF00202103 - [Caltech](https://authors.library.caltech.edu/39691). This is the source of Schettino et al.'s "fluorapatite eps = 9 to 10".
- **Geological apatite [M], 300 to 1000 MHz**: 8.85 to 9.65 (Church et al. 1988, via Schneider 2017, above).
- **Goethite, about 13 to 14 [Q]**: Schettino et al. (2024) cite Nelson, S., Lindroth, D., Blake, R. (1989). Dielectric properties of selected and purified minerals at 1 to 22 GHz. *J. Microwave Power Electromagn. Energy* 24, 213-220 (primary PDF read for the quote). I did not read Nelson et al. directly.
- **Hematite**: Schettino et al. (2024) write "hematite (eps_r ~ 19)" with **no reference attached** in the text [Q, unsourced]. Monti et al. (2015), scanning microwave microscopy at **3 GHz**, image hematite at **eps 12 to 15**, calcite at **8 to 9** and quartz at **4 to 5**. However, the 12 to 15 range was partly *assumed* for calibration ("the range [12-15] was assumed for the hematite"). They report hematite tan δ of about 4 to 9.4 (units and context unclear) - [arXiv 1510.08619](https://arxiv.org/abs/1510.08619) (primary PDF read). Citation: Monti, T., Tselev, A., Udoudo, O., Ivanov, I.N., Kingman, S.W., "High-resolution dielectric characterization of minerals: a step towards understanding the basic interactions between microwaves and rocks", arXiv:1510.08619. Journal version not verified. A compilation snippet also gives hematite plus magnetite at **15.0 at 50 MHz** (Stillman 2008); the snippet was garbled, so this is unverified.
- **Mn oxides, about 60 to 70 [Q]**: Schettino et al. (2024), citing Nelson et al. (1989), say the dielectric constant of manganese oxides "is very high, at around 60-70". They add that the black Mn layer should therefore be a low-velocity interval. The PDF text is column-interleaved here, so this was read from a garbled passage; verify against the published HTML.
- **Calcite**: **6.4 at 1 MHz** (Olhoeft 1989) and **7.8 to 8.5 at "radio" frequencies** (Keller 1989), via Martinez & Byrnes Table 2 - [KGS Table 2](https://www.kgs.ku.edu/Current/2001/martinez/table2.html). About 8 to 9 at 3 GHz (Monti et al.).
- **Gypsum**: **6.5 at 750 MHz** (Martinez & Byrnes 1999, via KGS Table 2) - [KGS Table 2](https://www.kgs.ku.edu/Current/2001/martinez/table2.html). **Conflict:** Schettino et al. (2024) use **gypsum eps = 2.37**, citing Giacomazzi, L., Scandolo, S. (2010). Gypsum under pressure: a first-principles study. *Phys. Rev. B* 81, 064103. A value of 2.37 from a first-principles study is most likely the *electronic (optical, high-frequency) dielectric constant ε∞*, not the radio-frequency value. This is my inference; I did not read Giacomazzi & Scandolo. If so, Schettino's argument that gypsum fill lowers bone eps is weaker than stated, and air-filled porosity is the dominant mechanism.
- Other minerals (Olhoeft 1989, 1 MHz, via KGS): quartz 4.5, albite 7.0, orthoclase 5.6, halite 5.9, kaolinite 11.8, montmorillonite 210 (clay polarization), pyroxene 8.5, olivine 7.2, mica 6.4 (750 MHz) - [KGS Table 2](https://www.kgs.ku.edu/Current/2001/martinez/table2.html)
- Dolomite: eps about **7 to 8** [Q], Schettino et al. (2024) citing Apel, D.B., Dezelic, V. (2005). *Int. J. Surf. Min. Reclam. Environ.* 19, 260-275 (primary PDF read for the quote).

**Porosity and pore-fill mechanism (as used for fossil bone)**
- Schettino et al. (2024) use a Clausius-Mossotti/Maxwell-Garnett mixing law, their eq. 9 (after Baklanov & Maex 2006): (eps_r − 1)/(eps_r + 2) = p(eps_f − 1)/(eps_f + 2) + (1 − p)(eps_s − 1)/(eps_s + 2). Their example of eps_s = 5, p = 0.5 and air fill gives **eps_r = 2.2**. From this they conclude that thin high-velocity layers and bones in the Ica sediments reflect "entrapment of air" in partly cemented sediment or bone pores (primary PDF read).
- **[D]** The same law with fluorapatite (eps_s = 9.8) and air fill gives eps = 4.3 at 30% porosity and 2.8 at 50%. CRIM gives 6.2 and 4.3. Whale bone is described as having "very high porosity" (Schettino et al. 2024, citing Wysokowski et al. 2020, *ACS Biomater. Sci. Eng.* 6, 5357-5367).
- Diagenesis per Schettino et al. (2024), citing Keenan, S.W. 2016, *Am. Mineral.* 101, 1943-1951, and Bosio et al. 2021, *J. S. Am. Earth Sci.* 105, 102924: bioapatite (hydroxylapatite) recrystallizes to secondary fluorapatite with larger crystallites and lower porosity. Later, apatite, dolomite, quartz, gypsum and Fe/Mn oxides precipitate in the pores. "This permineralization … is critical in determining the final dielectric permittivity of the fossil bones" (primary PDF read).
- Schneider (2017): "As dry bone weathers and becomes more porous, its relative permittivity decreases." In dry sand this lowers contrast and detectability. In silt or clay hosts (eps 5 to 30) a lower bone eps could *raise* contrast, but those hosts attenuate more (primary PDF read).
- Tinelli et al. (2012) call explicitly for "laboratory experiments to determine EM characteristics of different types of bones (mainly electric permittivity)". That confirms that no such fossil-bone data existed as of 2012 (primary PDF read).

### Inferences
- A table-ready bone-eps menu for gprMax (GPR band):
  - air-filled porous or weathered fossil bone: **2 to 5**
  - dry dense bone mineral: **3 to 5** (Schneider model inversion) or **8.3 to 10.5** (geological apatite or fluorapatite, measured)
  - modern humid bone: **7.7 to 10.6**
  - goethite-impregnated: trending toward **13 to 14**
  - hematite-impregnated: **12 to 19**
  - Mn-oxide-coated: thin layers with very high eps (**60 to 70**, quoted)
  - wet, fresh, saline bone (biomedical): **about 12 to 25** at 0.1 to 1 GHz, conductive. Use for forensic or fresh scenarios only.
- The conflict between Schneider's "dry mineral grain 3 to 5" and measured apatite (9 to 10) is unresolved. The dry-grain figure comes from mixing-model inversion on humid thin sections, which can absorb errors such as air gaps at the electrodes. For bone that is fully mineralized to fluorapatite with no voids, about 9 to 10 is the better-supported matrix value.
- **[D]** Implied r values for the project hosts:
  - **Limestone (8.4):** air-porous bone (2.2) +0.32; gypsum (6.5) +0.06; calcite (8) +0.01; modern bone (8.5) −0.003; apatite (9.2) −0.02; fluorapatite (9.8) −0.04; goethite (13.5) −0.12; hematite (19) −0.20.
  - **Dry sand (4):** air-porous bone (2.2) +0.15; fluorapatite (9.8) −0.22; goethite (13.5) −0.30; hematite (19) −0.37 (outside the ±0.30 sweep); Mn oxide (65) −0.60.
  - **Schneider sandbox (sand 3.5):** bone 8.5 −0.22 (measured-analog case); 60% weathered (5) −0.09; 80% weathered (3.35) +0.01.
  - So fluorapatite bone in limestone is close to a null. Detectable fossil bone in limestone must be either porous (r > 0) or Fe-mineralized (r < 0).

### Gaps
- No lab measurement of *fossil, permineralized* bone (Fe, Mn, silica or calcite filled) at 100 MHz to 2 GHz was found. The one fossil sample (mammoth, Schneider 2017) is Quaternary and not permineralized.
- The Gabriel et al. (1996) cortical and cancellous values at 100 MHz, 1 GHz and 2 GHz could not be retrieved from the primary tables or the IFAC calculator. Only one secondhand 1 GHz value is listed above.
- Nelson et al. (1989) was not read directly, so the goethite 13 to 14 and Mn-oxide 60 to 70 values are only verified as quotations in Schettino et al.
- I found no measured hematite value at GPR frequencies (100 MHz to 2 GHz) in a primary source. The hematite "~19" in Schettino et al. carries no citation.
- No mineral conductivities in the GPR band were found for goethite or hematite. Hematite is a semiconductor, and pore-filling Fe oxides could add loss; this is unquantified.

---

## Q2. Permittivity (and conductivity) of limestone, chalk, marl, sandstone, diatomite and sand at GPR frequencies

### Takeaway
The standard compilations give limestone eps **4 to 8** (Davis & Annan 1989) or **7 dry / 8 wet** (Daniels 1996), both at 100 MHz. Field velocities from Garilli et al. (2023) imply **7.2 to 9.4** for hard Cretaceous limestone at 2 GHz. Dry sand is **3 to 6** and wet sand **10 to 30**. The project's limestone eps 8.4 sits inside the Garilli-derived range and at the top end of the compilations. Values for chalk, marl and diatomite were not found in primary compilations.

### Cited Findings
- Martinez, A., Byrnes, A.P. (2001). Modeling dielectric-constant values of geologic materials: an aid to ground-penetrating radar data collection and interpretation. *Current Research in Earth Sciences*, Kansas Geological Survey Bulletin 247, part 1. Table 1, all at **100 MHz**, compiling Davis & Annan (1989) [DA] and Daniels (1996) [D] - [KGS Table 1](https://www.kgs.ku.edu/Current/2001/martinez/table1.html):
  - air 1; fresh water 80 (DA) / 81 (D); sea water 80 (DA)
  - sand, dry: 3 to 5 (DA), 4 to 6 (D)
  - sand, wet: 20 to 30 (DA), 10 to 30 (D)
  - sandstone, dry: 2 to 3 (D). This is surprisingly low; treat with caution.
  - sandstone, wet: 5 to 10 (D)
  - limestone: 4 to 8 (DA); limestone dry 7, wet 8 (D)
  - shales 5 to 15 (DA); shale wet 6 to 9 (D)
  - silts 5 to 30 (DA)
  - clays 5 to 40 (DA); clay dry 2 to 6, wet 15 to 40 (D)
  - sandy soil dry 4 to 6, wet 15 to 30 (D)
  - granite 4 to 6 (DA)
  - salt 5 to 6 (DA), 4 to 7 (D)
- Primary references behind that table:
  - Davis, J.L., Annan, A.P. (1989). Ground-penetrating radar for high-resolution mapping of soil and rock stratigraphy. *Geophysical Prospecting* 37, 531-551. doi:10.1111/j.1365-2478.1989.tb02221.x (citation from my knowledge, not re-fetched).
  - Daniels, D.J. (1996). *Surface-Penetrating Radar*. IEE, London.
- Limestone conductivity **0.5 to 2 mS/m** with eps 4 to 8, in a UBC course table derived from the USACE/Davis & Annan values - [UBC EOSC 350 notes](https://www.eoas.ubc.ca/courses/eosc350/content/exercises/app_2a8/gpr-notes.htm). A UBC table also lists limestone velocity at **0.12 m/ns** (eps about 6.2 [D]) - [UAlberta notes](https://sites.ualberta.ca/~unsworth/UA-classes/223/notes223/223E1-2009.pdf) (search snippet).
- Schneider (2017) Table 1.1 reproduces Davis & Annan (1989) eps, conductivity, velocity and attenuation at 100 MHz (primary PDF read). His sandbox of "clean, dry, fine-grained play sand (predominantly quartz)" gave a **hyperbola-fit velocity of 0.16 m/ns**, so eps about **3.5** [D]. He modelled the sand as eps 3.5, 1000 Ωm.
- **Garilli et al. (2023)**, hard late Cenomanian or Aptian-Albian lagoonal limestone, Pizzo Muletta, Grotta Lunga cave (Capaci, Sicily), 2 GHz. Synthetic-hyperbola velocities were **10.37 cm/ns** (A4, LID002/TID017), **9.77** (A1, LID012), and **10.50 and 11.20** (Zone 2, TID010/LID004). These convert to **eps 8.36, 9.42, 8.15 and 7.16** [D]. The authors say these match published velocities for Palaeozoic-Mesozoic limestones and cite Jeannin et al. 2006; Reynolds 2011; Mustasaar et al. 2012; Senechal et al. 2013, *Near Surface Geophysics* 11, 283-291 (karstified limestone reservoir); and Łyskowski et al. 2014. No permittivity or conductivity is given (primary PDF read).
- **Diatomaceous and dolomitic sediments, Pisco Fm (Schettino et al. 2024):** dolomite layers eps about 7 to 8 [Q]. The host diatomaceous sediments are described as having a "dielectric constant [that] does not exceed 7-8". Thin, ultra-high-velocity layers are attributed to air in partly cemented sediment (eps about 2.2 by their mixing law). The Perro key bed (anhydrite, quartz, goethite, gypsum, illite) is a high-velocity layer (primary PDF read). No numeric diatomite host eps is reported beyond these statements.
- **Pliocene silty sands, Tuscany (Tinelli et al. 2012):** average velocity **12 cm/ns** from diffraction-hyperbola fitting at 200 MHz, so eps about **6.2** [D] (primary PDF read).
- **Lower Globigerina Limestone, Malta:** an M.Sc./thesis entry measured saturated and dry samples over a band matching a 2 GHz GPR, but no values could be extracted - [UM OAR 27562](https://www.um.edu.mt/library/oar//handle/123456789/27562). Unverified.
- An Iowa State GPR teaching note states limestone eps is about 7, and that dry sand over limestone gives only a weak reflection - [ISU GPR_0](https://faculty.sites.iastate.edu/beresnev/files/inline-files/GPR_0.pdf) (search snippet).

### Inferences
- Recommended host ranges (100 MHz to 2 GHz, low-loss):

| Host | eps (dry) | eps (wet) | sigma (mS/m) | Basis |
|---|---|---|---|---|
| Dry quartz sand | 3 to 6 (3.5 measured in Schneider's sandbox) | 10 to 30 | about 0.01 to 1 | DA89/D96; Schneider 2017 |
| Limestone, hard | 7 to 9.4 (field, Garilli) | 8 (D96) to about 12+ | 0.5 to 2 | Garilli 2023 [D]; DA89; D96 |
| Limestone, porous or karstic | 4 to 7 | 8+ | 0.5 to 2 | DA89 lower bound |
| Sandstone | 2 to 3 (D96, suspect) to about 5 | 5 to 10 | - | D96 |
| Dolomite | 7 to 8 | - | - | Apel & Dezelic 2005 via Schettino |
| Diatomaceous sediment (Pisco) | ≤ 7 to 8; air-rich layers about 2 | - | - | Schettino 2024 |
| Pliocene silty sand | about 6.2 (field) | - | - | Tinelli 2012 [D] |
| Clay / marine clay | 2 to 6 | 15 to 40 | high (attenuating) | D96 |

- The project's limestone eps of 8.4 is well supported: it is the midpoint of Garilli's 7.2 to 9.4. Note that at this host eps, measured apatite (8.9 to 9.8) and humid modern bone (8.5) give |r| < 0.04, close to a null.

### Gaps
- No primary GPR-band measurements of **chalk, marl or diatomite** were found. Cassidy (2009, in Jol ed., *Ground Penetrating Radar: Theory and Applications*, Elsevier) and Topp et al. (1980) were not accessed.
- CRIM and Topp relations are standard (Topp, Davis & Annan 1980, *Water Resour. Res.* 16, 574-582). The citation is from my knowledge and was not re-fetched this session.

---

## Q3. Published GPR surveys of fossils and bones (real-data anchors)

### Takeaway
Only a handful of fossil-GPR papers show bones that were later confirmed by excavation. These are Tinelli et al. 2012 (sirenian, Tuscany, 200 MHz), Schettino et al. 2024 (whale, Peru, 400 MHz, with polarity-resolved trace analysis) and Main & Hammon 2003 (sauropods, Texas). Garilli et al. 2023 (Sicily, 2 GHz) is an *unexcavated* inference, and gives velocities but no polarity. Several dinosaur surveys in the Morrison Formation (Gillette/Schwartz at the Seismosaurus site; Gardner & Taylor 1994; Meglich 2000) were negative or unconfirmed. Schettino et al. 2024 is the only one that reports reflection polarity explicitly.

### Cited Findings

**Survey table** (✓ = confirmed by excavation)

| Study | Site / host | Freq / system | Bones detected? | Polarity reported | Velocity → eps | Digitizable figures |
|---|---|---|---|---|---|---|
| Schettino et al. 2024, *Remote Sens.* 16, 3858, doi:10.3390/rs16203858 | Cerro Los Quesos, Ica Desert, Peru; Miocene Pisco Fm diatomaceous/dolomitic sediment; about 15 m partially buried whale (CLQC-27, Cetacea indet.); bones mostly 0.2 to 1 m deep | GSSI SIR 4000, 200 and **400 MHz** (whale survey at 400 MHz); 50 scans/m | ✓ vertebrae, ribs, cranium/rostrum, mandibles; partly excavated | **Yes.** Bones are "thin structures, bounded by strong reflectivity peaks of opposite polarity"; bones are **high-velocity (low-eps)** intervals; the Mn/Fe oxide envelope adds a +/−/+ triplet | Hosts ≤ 7 to 8; bones low eps by inference (air) | B-scans, traces and reflectivity diagrams in Figs. 7 to 13; amplitude slices in Fig. 9; supplementary Excel forward models. Also a 900 MHz Dinosaur Ridge **footprint** profile from L. Conyers, 2018 (Fig. 14) |
| Garilli et al. 2023, *Cretaceous Res.* 150, 105582, doi:10.1016/j.cretres.2023.105582 | Grotta Lunga cave wall, Capaci, NW Sicily; hard Cretaceous limestone (Pizzo Muletta); theropod long bone exposed in 2005 | IDS RIS MF Hi-Mod, **2 GHz** monostatic; grid lines at 0.2 m (Zone 1) and 0.1 m (Zone 2) | Inferred: hyperbolas from objects 0.1 to 0.5 m deep, areas A1 to A5 (0.01 to 0.4 m²). **Not excavated.** The exposed bone itself could not be scanned | **No.** Hyperbola fitting, Kirchhoff migration and Hilbert envelope only | 9.77 to 11.20 cm/ns → eps 7.2 to 9.4 [D] | Radargrams in Fig. 4B-G; hyperbola fits in Fig. 5; migration in Fig. 6; Hilbert transform in Fig. 7 |
| Tinelli, C., Ribolini, A., Bianucci, G., Bini, M., Landini, W. 2012, *C. R. Palevol* 11, 445-454, doi:10.1016/j.crpv.2012.04.002 | Arcille near Grosseto, Tuscany; Early Pliocene silty sands under a sunflower field; sirenian *Metaxytherium subapenninum* | **200 MHz** monostatic; band-pass 160 to 800 MHz | ✓ skull with tusks at 0.20 to 0.25 m; mandible and ribs 0.26 to 0.30 m; vertebrae and ribs to 0.40 m. Dense, pachyostotic ribs gave the strongest zone. Some bones gave no reflection; some reflections were concretions or plough voids | **No** (amplitude and "high back-scattered energy" only) | 12 cm/ns → eps about 6.2 [D] | B-scans in Figs. 4 and 6; C-scans in Figs. 3 and 5; excavation grid in Fig. 7 |
| Main, D.J., Hammon III, W.S. 2003, *Cretaceous Res.* 24(3), 335-345, doi:10.1016/S0195-6671(03)00047-8 | Two sauropod quarries, Lower and Upper Cretaceous, Texas | Not verified | ✓ fossils located and excavated using GPR anomaly maps. GPR "cannot yet distinguish between fossil bone and carbonate concretions"; best for fossils > 1 m at < 2 m depth in dry sandy settings | Not verified | Not verified | Not verified (paywalled) |
| Meglich, T.M. 2000, Proc. 8th Int. Conf. GPR, *SPIE* 4084, 536-541 | Dinosaur Ridge, Morrison, Colorado; Morrison Fm sandstone outcrop | Not verified | **Conflicting.** Tinelli et al. 2012 say Meglich "reached the same conclusion" as Gardner & Taylor (GPR not confirmed). Schettino et al. 2024 present it as a similar trace-based technique on goethite-mineralized bones | The abstract says the bones contain about **15% Fe2O3**, so "a strong reflection is expected"; Schettino states the bones are goethite-mineralized with eps "much higher than the surrounding sandstone" (implies negative top reflection) | - | Unknown |
| Gardner, S.P., Taylor, L.H. 1994, Wyoming Geol. Assoc. Guidebook, pp. 39-41 | Bone Cabin Quarry, Morrison Fm, Wyoming | 300 and 500 MHz (search snippet, unverified) | Not confirmed by excavation | - | - | - |
| Gillette, D.D. 1992 (GSA Abstr. 24(6), 14); 1994b (*Seismosaurus: The Earth Shaker*, Columbia UP, ch. 4, pp. 43-55); Schwartz 1994 (GSA Abstr. 26(7), 472) | Seismosaurus (Diplodocus) site, Brushy Basin Mbr, Morrison Fm, New Mexico | - | **Without success** (Tinelli 2012). Radar and magnetometer predictions of more bone were not confirmed by coring; radar is useful "only if there were sufficient difference between the bone and the rock" | - | - | - |
| Carrozzo et al. 2003 (SAGEEP Proc.) | Blocks of "Pietra Leccese" biomicrite with known vertebrate fossils, Apulia | - | Success "confirmed", but the response differed strongly between the three blocks | - | - | - |
| Bernhardt et al. 1988; Borselli et al. 1988 | Rotonda (Potenza) lacustrine clays and Pietra Leccese; Colfiorito (Perugia) Pleistocene lacustrine mammal deposit | - | Results "satisfactory" | - | - | - |
| Ercoli, M., Bizzarri, R., Baldanza, A., Bertinelli, A., Mercantili, D., Pauselli, C. 2021, *Geosciences* 11, 386 | **Bargiano**, Central Italy; Early Pleistocene marine clay (conductive) | Not verified | "Fossil structures" with FDTD modelling and attribute analysis | Not verified | Not verified | Likely (open access, MDPI) |
| Leucci, G. 2013, *Archaeology* 2, 28-37 | "A ground penetrating test to detect vertebrate fossils" | Not verified | Not verified | Not verified | - | - |
| Schneider 2017 (PhD, Kansas) | Indoor sandbox of dry quartz play sand; modern bison bones at 0.6 to 0.8 m; plus one mammoth sample measured in the lab only | PulseEKKO, **1 GHz** and 500 MHz; 2 cm traces, 0.1 ns sampling | ✓ bone layer (RMS 392 mV) and a single bone (RMS 294 at 1 GHz). 500 MHz also imaged the single bone, but similar false anomalies appeared. Default 500 MHz settings (0.2 ns, 5 cm) failed. A 30° dip cut amplitude by 53%. Weathered bone gave weaker returns | Not explicit; the bone is modelled as higher eps than the sand (negative top reflection implied) | 0.16 m/ns → 3.5 [D] | Figs. 4.3 to 4.7 (B-scans and models); ch. 5 polarization data |

Sources for the rows above:
- Schettino et al. 2024 and Garilli et al. 2023: primary PDFs read. [Crossref](https://api.crossref.org/works/10.3390/rs16203858); [Semantic Scholar record for Garilli](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1016/j.cretres.2023.105582?fields=title,authors,abstract,year,venue,externalIds)
- Garilli et al. 2023 full author list: Garilli, V., Corrao, M., Grippi, S., Leotta, C., Sorbello, G., Galletti, L., Cillari, A., Guzzetta, D., Pollina, F., Sander, P.M., Buffetaut, E.
- Tinelli et al. 2012: [primary PDF](https://sciencepress.mnhn.fr/sites/default/files/articles/pdf/comptes-rendus-palevol2012v11f6a05.pdf). The same paper's literature review supplies the Gillette, Schwartz, Gardner & Taylor, Meglich, Carrozzo, Bernhardt and Borselli summaries.
- Main & Hammon 2003: [ScienceDirect abstract](https://www.sciencedirect.com/science/article/abs/pii/S0195667103000478) (search snippet).
- Meglich 2000: [SPIE](https://www.spiedigitallibrary.org/conference-proceedings-of-spie/4084/0000/Use-of-ground-penetrating-radar-in-detecting-fossilized-dinosaur-bones/10.1117/12.383626.short); [Semantic Scholar](https://www.semanticscholar.org/paper/Use-of-ground-penetrating-radar-in-detecting-bones-Meglich/4010df04ed4dcfedd788c9a96c884c35e97e2803). The SPIE DOI is 10.1117/12.383626.
- Seismosaurus: [Columbia Seismosaurus ch. 4](http://www.columbia.edu/dlc/cup/gillette/gillette14.html) (search snippet; the page returned 403 on fetch).
- Ercoli 2021 and Leucci 2013: citations only, from the Schettino et al. 2024 reference list.
- Schneider 2017: [KGS](https://www.kgs.ku.edu/Odyssey/Theses/Schneider_Dissertation_2017.pdf).
- The EGU 2023 press release on the Ica whale describes a 200 m × 104 m survey and a detailed 5 × 12 m block. Its amplitude slice at **65 cm** depth (Ghezzi et al.) shows the whale outline before excavation, next to an orthophoto taken after excavation. Conference abstract: EGU23-10974 - [EGU press release PDF](https://www.egu.eu/media/filer_public/3d/92/3d9280c5-4fed-4af2-9672-abbc57e6bf54/a_whale_of_a_time_-_scientists_illuminate_details_of_buried_miocene_whale_skeleton_with_ground_penetrating_radar.pdf) (primary PDF read)
- Other related records: a GPR study of the Upper Morrison near Thermopolis, Wyoming (stratigraphy and geochemistry; called helpful for finding future bone-bed sites) - [ResearchGate](https://www.researchgate.net/publication/340639392); a 2020 AGU abstract on GPR for paleontological features in ash beds - [ADS](https://ui.adsabs.harvard.edu/abs/2020AGUFMNS015..09P). Neither was assessed in detail.

### Inferences
- The best real-data anchors for digitization:
  1. **Schettino et al. 2024**: open access (CC-BY), excavation-confirmed, polarity-resolved traces, low-eps bone case. Figs. 10 to 12 show traces T1/T2 with reflectivity spikes.
  2. **Tinelli et al. 2012**: excavation-confirmed B-scans at 200 MHz in silty sand, no polarity. Elsevier copyright.
  3. **Garilli et al. 2023**: limestone host at 2 GHz, unconfirmed targets, Elsevier.
  4. **Ercoli et al. 2021 (Bargiano)**: open access (MDPI), conductive clay host with FDTD comparisons. This is likely the "Bargiano" in the project notes, but it is unverified.
- No excavation-confirmed fossil-bone GPR record in limestone exists. Garilli's targets are inferred bones.

### Gaps
- Antenna frequency, polarity and figures were not verified for Main & Hammon 2003, Meglich 2000, Gardner & Taylor 1994, Ercoli et al. 2021 or Leucci 2013 (paywalled, or not fetched within budget).
- No "Vaughn" GPR paper at the Seismosaurus site was found. The documented Seismosaurus GPR workers are Gillette (1992, 1994) and Schwartz (1994).
- No GPR surveys of fossil whales in Chile or Atacama, or of mammoths in the field, were found in this pass. The only mammoth data are Schneider's lab sample.

---

## Q4. Reports of fossil bone as high-eps (negative top polarity) vs low-eps (positive top polarity) targets, and the diagenetic explanation

### Takeaway
Only Schettino et al. (2024) report polarity explicitly for real fossil bone. Their Ica whale bones are **high-velocity, low-eps** intervals: under their convention a positive spike means a velocity increase or eps decrease going down, so the top of the bone is positive. The bones are bracketed by opposite-polarity spikes, and Mn and Fe oxide layers add a "+ − +" triplet. They explain the low eps as air (and, they argue, gypsum) in very porous whale bone. The **high-eps** case for fossil bone rests only on Meglich (2000), with iron-oxide or goethite bones in Morrison sandstone, as characterized secondhand, and on Schneider's (2017) humid modern bone in dry sand. Neither reports observed polarity explicitly.

### Cited Findings
- Schettino et al. (2024) convention: "Peaks with a positive or negative polarity always show an increase or decrease in velocity, respectively (caused by a corresponding decrease or increase in dielectric permittivity)." Negative-polarity arrivals are modelled as 270°-phase Ricker wavelets (primary PDF read).
- "The fossil bones at Site P4A appear as high-velocity intervals, especially relative to the underlying sediments … while the reflectivity peak at the upper interface can be either very strong or just noticeable, the lower reflection is always strong. When both reflection peaks have a large amplitude … this is most likely a consequence of air being entrapped in the pores and cavities of the buried bones" (primary PDF read).
- Bones are "detected as thin structures, bounded by strong reflectivity peaks of opposite polarity" (Fig. 10 caption). Bone detection works partly through constructive interference of the top and bottom reflections from sub-resolution thin bodies (Fig. 3c), "and, to some extent, from dielectric contrasts". The correlation analysis indicates that "bones may not have a strong dielectric contrast with respect to the embedding materials" (primary PDF read).
- The yellow-black-red (YBR) envelope follows the carcass outward: apatite-rich yellow layer, then a black Mn-oxide layer under 1 cm thick, then a red Fe-oxide-rich layer. Per the text, the Mn-oxide layer should appear as a low-velocity interval (Mn oxides eps about 60 to 70). The reflectivity shows a triplet of strong spikes, positive-negative-positive (+ − +). This passage was read from garbled, column-interleaved PDF text; confirm the exact wording in the HTML version (primary PDF read).
- The diagenetic argument quoted earlier: abundant gypsum (eps_r = 2.37, a value disputed above) plus air (eps_r = 1) in the cavities "would yield a quite low average dielectric constant for the bones, despite the intermediate value of fluorapatite (eps_r = 9-10)". By contrast, "late mineralization by iron-bearing minerals like hematite (eps_r ~ 19) would result in a rather high degree of dielectric contrast … In this instance, a skeleton would be detected as a low-velocity structure. The presence of an iron and manganese oxide envelope helps the individuation of buried fossils" (primary PDF read).
- Dinosaur Ridge (Meglich 2000), per Schettino et al. 2024: "the bones were mineralized by iron oxide, mainly in the form of goethite, with a dielectric permittivity much higher than the surrounding sandstone of the Morrison Formation" (primary PDF read). The Meglich abstract states about 15% Fe2O3 and that a strong reflection is "expected" - [Semantic Scholar](https://www.semanticscholar.org/paper/Use-of-ground-penetrating-radar-in-detecting-bones-Meglich/4010df04ed4dcfedd788c9a96c884c35e97e2803) (search snippet). The observed polarity is not documented in what I accessed.
- Schneider (2017) chapter 5 frames all its sandbox polarization results "in depositional settings where the relative permittivity of the animal bone is higher than the surrounding matrix as shown here" (primary PDF read). This is the high-eps case: bone eps about 8.5 to 9 in sand eps 3.5. Note that Schneider's "polarization" means antenna-orientation (co-pole vs cross-pole) effects, not reflection sign.
- Tinelli et al. (2012) attribute the strongest returns to dense, pachyostotic and osteosclerotic sirenian ribs. Missed bones are attributed to heterogeneous bone density and the vertical resolution of λ/4 (0.12 to 0.13 m at 200 MHz). No polarity analysis (primary PDF read).

### Inferences
- Both signs are physically plausible and are documented, or argued, in the literature. The sign depends on pore fill and host:
  - **Positive top reflection (r > 0):** porous, air-filled fossil bone. Documented by Schettino et al. 2024 for Pisco whales. This is most likely for large, porous cetacean bone in dry desert sediments.
  - **Negative top reflection (r < 0):** Fe-oxide-impregnated bone (Morrison dinosaurs, as characterized by Meglich and Schettino), humid modern bone in dry sand (Schneider), and dense osteosclerotic bone in low-eps sand (Tinelli, by implication).
  - **Thin very-high-eps Mn layers** produce a characteristic + − + triplet around the bone regardless of the bone's own sign.
- This supports the project's amended H1 (`docs/notes/09_research_hypothesis.md`, A1). The real-data evidence for the negative-polarity fossil case is weaker than for the positive case, because no published figure explicitly shows a negative top reflection from fossil bone.

### Gaps
- I found no published radargram where fossil bone is *shown and labelled* as a negative-polarity (high-eps) reflector.
- No polarity information was available for Garilli et al. 2023 (limestone). Their bone, if fluorapatite-dominated, would be close to a null in eps 7 to 9 limestone. The strong hyperbolas they see would then imply either Fe mineralization or porosity and voids. Equally, they could come from karst voids, which the authors consider unlikely but do not exclude.

---

## Q5. Forensic GPR on buried skeletal remains

### Takeaway
Controlled pig-grave studies by Schultz and colleagues find that **500 MHz** gives better detail for shallow graves and **250 MHz** is better for deep ones. Detection depends strongly on soil moisture and decomposition stage. Skeletonized remains give much weaker (half-)hyperbolas than fleshed bodies, and the grave cut or backfill is often the more prominent target. No forensic study found here reports reflection polarity or bone permittivity.

### Cited Findings
- Schultz, J.J., Martin, M.M. (2011). Controlled GPR grave research: comparison of reflection profiles between 500 and 250 MHz antennae. *Forensic Sci. Int.* 209, 64-69. Reference confirmed in the Schneider 2017 bibliography. In a Spodosol, the pig grave was detectable at 6 months with both antennas; 500 MHz gave more detail inside the grave, including soil disturbance and the carcass - [OJP abstract](https://ojp.gov/ncjrs/virtual-library/abstracts/controlled-gpr-grave-research-comparison-reflection-profiles) (search snippet).
- Schultz, J.J. (2008). Sequential monitoring of burials containing small pig cadavers using GPR. *J. Forensic Sci.* 53(2), 279-287. Used 500 MHz in sand; cadavers at 0.50 to 0.60 m and 1.00 to 1.10 m. Deeper bodies may stay detectable longer because they decompose more slowly - [OJP abstract](https://ojp.gov/ncjrs/virtual-library/abstracts/sequential-monitoring-burials-containing-small-pig-cadavers-using) (search snippet). Volume and pages are from my knowledge and unverified.
- Schultz, J.J., Martin, M.M. (2012). Monitoring controlled graves representing common burial scenarios with GPR. *J. Appl. Geophys.* 83, 74-89. Twelve-month monitoring: 500 MHz is better for shallow graves and 250 MHz for deep ones (fewer non-target anomalies), and a combination of the two is optimal. Dry soil reduced grave demarcation - [OJP abstract](https://www.ojp.gov/ncjrs/virtual-library/abstracts/monitoring-controlled-graves-representing-common-burial-scenarios) (search snippet). Volume and pages unverified.
- NIJ final report: Schultz, J.J. et al., *Detecting Buried Remains Using Ground-Penetrating Radar*, NIJ grant report 238275 - [OJP PDF](https://ojp.gov/pdffiles1/nij/grants/238275.pdf) (not opened).
- Further findings from search snippets of forensic sources whose individual attribution was not confirmed:
  - skeletonized remains show "much lower-amplitude half-hyperbolic reflections" than less-decomposed remains
  - grave fill or a broken soil horizon gives a high-amplitude horizontal reflection
  - in pig studies, the hyperbolas came from the carcasses, not from the disturbed soil
  - lengthwise scans show long reflections, and scans across the torso show hyperbolas
  - the lowest-frequency antennas gave the highest SNR, though all frequencies detected the grave (likely Booth & Pringle 2016)
  - 800 MHz located buried crania but needed finer line spacing to resolve individual bones

  Candidate sources: [Booth & Pringle manuscript](https://eprints.whiterose.ac.uk/93304/7/Booth%20and%20Pringle%20-%20Manuscript%20-%20Resubmission.pdf); [Fletcher, UCF thesis](https://sciences.ucf.edu/anthropology/wp-content/uploads/sites/2/2013/09/Fletcher_Joanna_M.pdf); [Bournemouth EIGG paper](https://eprints.bournemouth.ac.uk/11151/2/EIGG_Fenn_Cheetham_%26_Pile.pdf).
- Schneider (2017) on archaeological context: graves and recent burials leave a "sizable disturbed soil signature that would mask the bone target", which is why he used a clean-sand sandbox (primary PDF read).

### Inferences
- Forensic results support (a) 400 to 1000 MHz for bone-scale targets at depths under 1 m; (b) dense sampling (≤ 2 cm traces, ≤ 0.1 ns at 1 GHz per Schneider); and (c) the expectation that bare bone is a weak target compared with excavation or backfill contrasts. For the gprMax project this argues for including disturbed-fill or cut distractors, if a "grave-like" scenario is ever modelled.

### Gaps
- No forensic paper reporting **reflection polarity** of bone, or measured eps of buried skeletal remains, was found. The individual attributions for the skeletonization and amplitude claims above need checking against the full papers.
