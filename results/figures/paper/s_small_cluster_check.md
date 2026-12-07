| arm | estimate | metric | point | percentile 95% | BCa 95% | drop one group, range | sign-flip p | reading changes? |
|---|---|---|---|---|---|---|---|---|
| YOLOv8n, A3 labels (main) | H1a | IoU 0.5 | 0.759 | [0.659, 0.823] | [0.694, 0.854] | 0.735 to 0.771 | 0.0002 | no |
| YOLOv8n, A3 labels (main) | H1a | column hit | 0.103 | [0.058, 0.141] | [0.069, 0.157] | 0.093 to 0.110 | 0.0002 | one group drop takes it under 0.10 |
| YOLOv8n, A3 labels (main) | mirror D | IoU 0.5 | 0.597 | [0.546, 0.630] | [0.563, 0.645] | 0.588 to 0.606 | 0.0002 | no |
| YOLOv8n, A3 labels (main) | mirror D | column hit | 0.024 | [-0.022, 0.061] | [-0.022, 0.061] | 0.014 to 0.037 | 0.3219 | no |
| YOLOv8n, envelope input (A5) | H1a | IoU 0.5 | 0.929 | [0.871, 0.958] | [0.890, 0.967] | 0.919 to 0.936 | 0.0002 | no |
| YOLOv8n, envelope input (A5) | H1a | column hit | 0.105 | [0.046, 0.149] | [0.063, 0.167] | 0.087 to 0.117 | 0.0014 | one group drop takes it under 0.10 |
| YOLOv8n, envelope input (A5) | mirror D | IoU 0.5 | 0.687 | [0.629, 0.747] | [0.628, 0.746] | 0.673 to 0.702 | 0.0002 | no |
| YOLOv8n, envelope input (A5) | mirror D | column hit | 0.017 | [-0.020, 0.051] | [-0.014, 0.056] | 0.010 to 0.027 | 0.4587 | no |
| YOLOv8n, physics labels (A6) | H1a | IoU 0.5 | 0.697 | [0.575, 0.754] | [0.622, 0.776] | 0.679 to 0.721 | 0.0002 | no |
| YOLOv8n, physics labels (A6) | H1a | column hit | 0.042 | [0.004, 0.079] | [0.012, 0.098] | 0.022 to 0.048 | 0.0480 | no |
| YOLOv8n, physics labels (A6) | mirror D | IoU 0.5 | 0.600 | [0.502, 0.654] | [0.533, 0.674] | 0.578 to 0.626 | 0.0002 | no |
| YOLOv8n, physics labels (A6) | mirror D | column hit | 0.014 | [-0.024, 0.047] | [-0.017, 0.055] | -0.001 to 0.025 | 0.5615 | no |
| RT-DETR-l, A3 labels (A10) | H1a | IoU 0.5 | 0.802 | [0.681, 0.871] | [0.721, 0.897] | 0.778 to 0.827 | 0.0002 | no |
| RT-DETR-l, A3 labels (A10) | H1a | column hit | 0.122 | [0.069, 0.161] | [0.084, 0.178] | 0.112 to 0.135 | 0.0002 | no |
| RT-DETR-l, A3 labels (A10) | mirror D | IoU 0.5 | 0.617 | [0.521, 0.691] | [0.537, 0.705] | 0.595 to 0.637 | 0.0002 | no |
| RT-DETR-l, A3 labels (A10) | mirror D | column hit | 0.017 | [-0.003, 0.038] | [-0.002, 0.039] | 0.012 to 0.022 | 0.1633 | no |
