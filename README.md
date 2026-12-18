# LookAlign

**Color and illumination transfer from an aligned guide to the original photograph**

LookAlign transfers a color grade and spatially varying light from a guide image while retaining the source photograph’s geometry and texture. It estimates a field of color corrections in CIE Lab and applies it at the source resolution. The guide can be an AI-generated edit of the same scene.

![Source, AI guide, GenColor Fusion and LookAlign on a skyline and foliage, with matched 3× crops](examples/comparison.png)

*The yellow box marks the building enlarged in the middle row. The bottom row shows foliage from a second photograph. Each method receives the same registered pair.*

## Quick start

Use Python 3.10 or later. The package includes the trained weights and runs on CPU with NumPy, OpenCV and Pillow.

```bash
python -m pip install .
python -m lookalign examples/source.png examples/guide.png result.png
```

The command writes a new sRGB PNG. For your own images, first register the guide to the source and crop both to the same dimensions. LookAlign expects the same scene content at corresponding pixel locations.

### Python API

```python
import numpy as np
from PIL import Image
import lookalign

source = np.asarray(Image.open("examples/source.png").convert("RGB"))
guide = np.asarray(Image.open("examples/guide.png").convert("RGB"))
result = lookalign.transfer(source, guide, strength=0.8)
Image.fromarray(result).save("result-80.png")
```

The API accepts and returns H × W × 3 sRGB arrays with dtype `uint8`. To render several strengths from one estimate, call `edit = lookalign.fit(source, guide)` once and reuse `edit.apply(source, strength=0.5)`.

| CLI option | Effect |
| --- | --- |
| `--strength 0.8` | Scale the correction from 0 (original) to 1 (full transfer, default). |
| `--repair mask.png` | Request lighting reconstruction in white regions. Black leaves automatic detection active. |
| `--protect mask.png` | Preserve original pixels in white regions. Protection takes precedence over repair. |

Masks are grayscale images at source resolution. The Python equivalents are `repair=` and `protect=` with two-dimensional arrays in [0, 1].

## Method

1. **Estimate the illumination field.** LookAlign measures changes in lightness and chroma across the registered pair. Local statistics distinguish broad color changes from transitions between two lighting levels, such as a cast-shadow boundary.
2. **Detect content changes.** A confidence model uses local color ratios, texture agreement and edge structure to identify unreliable guide regions. Spatial consistency checks protect plausible shading across the original surface.
3. **Reconstruct the missing correction.** A second network predicts separate weights for lightness and chroma over nine candidate corrections. These include estimates from neighboring surfaces, robust local fits and the scene-wide color shift.
4. **Render at source resolution.** LookAlign upsamples the correction field and applies it to the original pixels. It uses a maximum long edge of 160 pixels for confidence estimation and 640 pixels for the field.

## Comparison with GenColor

We compare LookAlign with the released [GenColor Fusion implementation](https://github.com/NTUYWANG103/GenColor/tree/46ec83f8b765807a22bc34264f95896ae43b6100) from [GenColor, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/9ad996b5c45130de2bc00b60d8607904-Abstract-Conference.html). Both methods receive identical source and guide pixels. This evaluates the fusion stage in isolation. The scores below come from our paired evaluation.

| Evaluation | Pairs | GenColor Fusion | LookAlign |
| --- | ---: | ---: | ---: |
| Photographed shadows · boundary ΔE76 ↓ | 1,590 | 15.35 | **5.75** |
| Displaced content · error inside patch ΔE76 ↓ | 1,590 | **10.09** | 12.73 |
| Displaced content · visible shadow boundary ΔE76 ↓ | 1,590 | 15.59 | **6.55** |
| Color grading · full-image ΔE76 ↓ | 125 | 6.77 | **3.67** |

The shadow evaluation uses 1,190 ISTD and 400 SRD+ pairs at a 160-pixel long edge. Guides are degraded with noise and, for some pairs, blur, resampling or JPEG compression. Boundary error averages per-pixel Lab distance to the clean shadow photograph within the 5 × 5 morphological gradient of its shadow mask. The displaced-content evaluation reuses those pairs with a local patch moved in the guide. We score the altered patch and the remaining shadow boundary separately. The color evaluation uses paired graded photographs. The examples above are excluded from the scores.

LookAlign achieved lower error on photographed shadow boundaries and color grades. GenColor Fusion achieved lower error inside displaced patches. These controlled measurements do not establish a ranking on arbitrary generated images.

## Limitations

Fine shadows can soften, especially when they cross an area selected for reconstruction. Invented objects on plain backgrounds may survive automatic detection. Strong exposure changes can clip highlights or shadows. For a missed object, mark its location with `--repair` and inspect the surrounding lighting.

## Tests

```bash
python -m unittest discover -s tests
```
