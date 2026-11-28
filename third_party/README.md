# Third-party repositories

`repos.lock.json` records the exact upstream URL and commit for every public
baseline. `environment/clone_repositories.sh` checks out those commits,
initializes submodules, and applies the ordered patches under `patches/`.
Generated clones are ignored by the release repository.
The clone script hard-resets these generated checkouts to their locked commits
before each patch pass, so rerunning it also removes superseded patch content.

The upstream repositories retain their own licenses. Review each cloned
repository's license before redistribution. Dataset files and NVIDIA Video
Codec SDK / Texture Tools binaries are not redistributed by this artifact and
remain subject to their original terms.

The patches capture compatibility fixes, inference hooks, and experiment code
used by this artifact. All runtime inputs are supplied through command-line
paths or `ARTIFACT_*` environment variables.

RDO-Gaussian warm-start is implemented once, through the `ModelParams` field
and `Scene` loader in `patches/RDO-Gaussian/10_warmstart.patch`. The structural
validator rejects any second direct `--warmstart_ply` argparse registration;
this prevents the clean-checkout conflict that otherwise aborts `train.py`.
