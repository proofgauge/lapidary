# Qumran scroll interior view: reference and validation record

Status: optional rendering candidate. Implementation and test source reviewed
against base `511b21a4f12cf5643e677f99aa3747e4047f59b5`. No runtime execution,
before/after rendered image comparison, or historical-fidelity approval has
been completed for this candidate.

## Reference observations

* The Israel Museum's [Great Isaiah Scroll exhibition PDF](https://www.imj.org.il/sites/default/files/IMJ%20Great%20Isaiah%20Scroll%20Exhibition.pdf)
  was viewed on 2026-12-24 (cover photograph and the detail on p. 5). In these
  photographic details, the boundaries of the composed image do not in
  general correspond to the physical edges of a manuscript. Localized seams,
  fine texture, creases, and variation in handwriting are visible. The PDF
  photographs do not establish that the specific area shown is the opening of
  column I.
* The Museum's conservator's report, [Conserving the Great Isaiah Scroll:
  What We Know - and What We Still Don't](https://www.imj.org.il/en/node/6594533),
  April 2026, documents physical folds, hair-side traces, and the organization
  of writing within the scroll. Several material and historical questions
  remain unresolved.
* Lapidary's existing `docs/dss-proof-sheet.png` at the base commit was
  visually inspected. The four-sided darkening is visually prominent in
  the two Qumran Hebrew examples. A reference-inspired interior view should
  not automatically impose a physical edge on every side of a rectangular
  crop. This is an observation about the existing composition, not a
  quantitative judgment of authenticity.

The images above are references for observation. They are not bundled,
reproduced in outputs, traced, or included in this repository. The original
museum photographs and their rights remain with their respective rights
holders. This change does not certify the transcription, date, exact
dimensions, contour, or individual letter shapes of either manuscript.

## Scope

`qumran-scroll-crop` procedurally generates aged leather for an interior view
of a scroll. The crop disables the legacy rectangular albedo edge attenuation
and the corresponding artificial edge wear height contribution. It retains the
seeded interior leather/noise fields, color, ruling pattern (including its
legacy lateral fade), type and position of text, and existing geometry. It is
not a photograph-derived texture or a measured facsimile.

The existing `qumran-scroll`, `qumran_scroll`, and `dead-sea-parchment`
choices retain their legacy composition and behavior. No other material is
intentionally changed. Actual manuscript boundaries, seams, physical size,
ink morphology, and the ruling fade are outside this candidate's scope.

## Validation before adoption

Run `pytest tests/test_qumran_crop.py`, then the full `pytest` suite and
`ruff check src tests` in an authorized writable environment. The targeted
tests specify an exact same-seed comparison of the legacy surface against its
frozen edge composition recipe, preservation of crop-center material and text
layout, determinism, and the CLI, video (encoder mocked), RTI and Studio
preview entry points.

Render the same preset, dimensions, seed, and lights (e.g. 11 and 140 degrees)
on each surface. Inspect both images at normal output scale and magnified:
the crop should not look like a burnt or vignetted physical edge, and still
look like aged leather. Check that text remains distinguishable. Do not
claim likeness improvement until this visual comparison passes. The legacy
proof image remains unchanged until acceptance. The real encoder, browser
interaction, and reference-specific manuscript reconstruction must be checked
separately if claimed.
