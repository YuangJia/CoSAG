# Third-party notices

This inventory records visible origins; it does not replace upstream license
texts and is not a completed licensing audit.

- **3D Gaussian Splatting / GRAPHDECO:** source headers in `scene/`, `utils/`,
  `arguments/`, and renderers reference the Inria license (see
  [LICENSE.md](LICENSE.md)). Bundled rasterizer licenses include non-commercial
  research restrictions.
- **LangSplat-family implementations:** preprocessing, rendering, and evaluation
  reuse upstream research components. Confirm revisions and redistribution terms.
- **Segment Anything:** the LangSplat variant is bundled in
  `submodules/segment-anything-langsplat/`, with the original SAM license.
  Check model-weight terms separately.
- **simple-knn:** bundled in `submodules/simple-knn/` with its Inria license.
- **OpenCLIP:** installed separately; pretrained weights are downloaded separately.
- **GLM and other embedded dependencies:** preserve notices in their directories.

Existing licenses must remain with their components. Do not apply a permissive
root license to third-party code by implication. Confirm the original CoSAG
code license with its rights holders before public release. Dataset, annotation,
and pretrained-weight terms are independent.
