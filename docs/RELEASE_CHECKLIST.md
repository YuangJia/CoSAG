# Publication checklist

## Repository

- [ ] Confirm access to `YuangJia/CoSAG` and inspect its branches before pushing.
- [x] Verify the arXiv title, author list, link, and citation.
- [ ] Confirm original-code licensing and inventory upstream licenses.
- [ ] Resolve nested repositories in `submodules/`: use pinned Git submodules
      with `.gitmodules`, or vendor permitted source with its notices. Do not
      stage accidental gitlinks with no remote metadata.
- [ ] Exclude credentials, local configuration, caches, builds, and private paths.
- [ ] Test environment installation and Teatime evaluation.
- [ ] Inspect staged files and sizes before committing. No force push.

## Assets

- [ ] Locate the original paired Teatime RGB and CoSAG checkpoints.
- [ ] Verify data/annotation and weight redistribution permissions.
- [ ] Prepare the layout in `TEATIME.md`, keeping data out of Git history.
- [ ] Record provenance, code commit, sizes, SHA-256 hashes, and evaluator settings.
- [ ] Upload permitted assets and validate fresh downloads.
- [ ] Replace preparation notices with verified links and results.

## Website

- [ ] Review `docs/index.html` on mobile and desktop.
- [x] Add the author list and citation.
- [ ] Add approved paper visuals.
- [ ] In GitHub Settings → Pages, select GitHub Actions as publishing source.
- [ ] Run the Pages workflow and verify the returned deployment URL.
- [ ] Add the verified URL to README and the repository description.

The workflow assumes the publication branch is `main`. Confirm before pushing.
Draft pages do not advertise unpublished checkpoints as downloadable.
