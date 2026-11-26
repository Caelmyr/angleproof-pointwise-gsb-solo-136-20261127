# AngleProof

AngleProof is a local workbench for lenticular print inspection. An inspection board holds a flat reference plane, original print scans, artwork views and photographs at recorded angles. Each tool reads the oriented image coordinates and can retain its measurements, sources and downloads.

## Run

```sh
docker compose up --build --wait
```

Open [localhost:19942](http://127.0.0.1:19942). The Compose project binds the port to localhost and keeps the board database, original bytes, oriented rasters and saved artifacts in a named volume. Stop with `docker compose stop`; `docker compose down` retains the named volume. Adjust `ANGLEPROOF_PORT` if needed. On a machine with multiple BuildKit builders, `BUILDX_BUILDER=default` lets Docker use a locally cached Python base image. Set `ANGLEPROOF_PIP_INDEX` to an accessible wheel index when building.

The host route is Python 3.11 or 3.12 with the locked requirements installed. Run `./start.sh`, or point `ANGLEPROOF_PYTHON` to the Python executable in a virtual environment. Set `ANGLEPROOF_DATA` to a writable data directory and `PORT` to another port if needed.

## Try a board

1. Open **Prism carousel**. It is a synthetic example with artwork, a pitch scan, calibration controls and ten capture photographs. On **Readable angle bands**, run the marked contrast patches and adopt the result. Open **Adopted band probe** and read the same position in the source capture.
2. Select **Lens pitch and slant**, then **Extract a view** to read the scan's physical ribs. Use **Extracted pixel source** to check which scan positions supplied a decoded pixel.
3. Open the reference plane and run **Actual-size proof**. Save a reading to review it from **Saved readings** or package its original bytes, measurements and artifact files together.

| Tool area | Normal operation |
| --- | --- |
| Original evidence | Import a single-frame raster, read a stored pixel, choose a native evidence crop and retain untouched source bytes |
| Registration | Pair marks and fit a shift, affine or perspective placement. Inspect registered coordinates, shared coverage and signed image differences |
| View conditions | Estimate supported contrast bands, check repeats, translate angles to a viewing rail and read a location across captures |
| Rib geometry | Estimate pitch, slant and phase, read through a complete rib, count physical ribs between marked points |
| Artwork | Extract original view lanes with an aperture, trace an extracted pixel back to its taps or interlace selected artwork views |
| Production | Adopt a ruler or reconcile several native spans, make an actual-size PDF, build a test-ladder PDF or check the nearest trim and rib |
| Appearance | Estimate artwork mixing in observed regions, compare relative view color and inspect highlight candidates |
| Camera calibration | Examine neutral and gray-step charts, check black and flat support and inspect corrected channels |
| Optical detail | Measure a slanted edge or printed bar target in a photo or series |
| Defect evidence | Map local bright/dark marks, recurring positions, saturated captures and variation over angles |
| Fine-text reshoot | Circle fine words on the reference with a corroboration angle each, plan a minimum-travel order across rig stops, then re-check the saved plan in **Capture quality sweep** against imported originals |
| Measured crops | Inspect intensity histograms, transverse profiles, optical density, cut-line drift and straightened strips |
| Presentation | Download an aligned contact sheet or animated PNG, retain readings, compare saved readings and build an evidence ZIP |

## Coordinate and evidence conventions

- Coordinates refer to zero-based pixel centers in the EXIF-oriented image. Crop widths and heights count pixels. A physical cutting edge is half a pixel outside that crop's outermost pixel center.
- Ruler scale, lens model and field selections are adopted on the original used to measure them. A fitted placement belongs to its selected reference, and changing reference may require a new placement.
- A registration maps the selected reference plane to the corresponding photographed original. A source from the same pixel grid without a fitted placement uses identity. Pair evenly distributed marks before quantitative comparisons between captures from different positions.
- Image-space sampling uses valid opaque taps. Unsupported pixels have alpha 0 in measurement previews. A gray-card or RGB comparison is camera-relative.
- View bands use supported camera stations and guarded linear interpolation over the configured angular gap. A photo at one angle gives evidence only from that observation. A dissolve in the blink view is labeled as a visual preview.
- Fine-text reshoot plans circle reference-plane rectangles and give each an observation angle. A block is confirmed only by two **real imported originals** strictly flanking that angle, separated by at most the configured degrees, each framing at least the configured count of native original pixels (transparent and blown-white pixels excluded; a half-framed side fails the frame-coverage gate and keeps the block `pending` / 待补). Chosen rig detents that have not been shot are reported separately as `expected` / 可望补齐 and are never counted with existing captures. `reshoot-plan` returns the travel-minimized shooting order under the shot budget; supplying `minimum_complete` ranks plans that reach it first and then minimizes rig movement. Save the plan and pick it in `capture-sweep` ("Capture quality sweep · 拍摄质量扫查") to re-check after import; each result links the actual before/after original IDs.
- Pitch estimation assumes one straight, uniform lens family in the selected area. Printed proofs assume one planar scale. Print at 100% and confirm the 25 mm control on paper.
- Source PNG, JPEG, TIFF, WebP and BMP may be at most 17 MiB, 4,000 pixels on a side and 4.2 million pixels. Individual analysis and export budgets are tighter when a reading holds several images. A board can retain 48 originals, 140 MiB of original bytes and 96 saved readings. Evidence ZIPs are capped at 72 MiB.
- The practice asset is programmatically generated. Regenerate it with `python scripts/make_samples.py` using the locked runtime.

Backend line statistics can be reproduced with `python scripts/count_backend.py --project-root . --source-root . --output /tmp/angleproof-lines.json`.
