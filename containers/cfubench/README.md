# CfuBench solver image

Build this image from the repository root with:

```bash
python3 -m cfubench.image_build --tag cfubench/solver:p2
```

The build script creates a temporary Docker context containing the allowlisted
platform snapshot (`platform/repo`), the sandbox client helpers (`client/`) and
this Dockerfile. Do not invoke `docker build` directly against this directory:
those generated paths are supplied by `cfubench.image_build`.

The image contains the public platform sources, pinned toolchains and
prewarmed offline caches. It contains no private verifier, hidden driver,
credentials or Vivado. The platform manifest digest is recorded as an image
label and checked when `cfubench run --image` starts.
