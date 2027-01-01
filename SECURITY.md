# Security Policy

## Supported Versions

Security fixes apply to the current active platform line:

| Version | Supported |
| --- | :---: |
| `0.2.x` (`main`) | Yes |
| Historical v1 scripts (frozen archive) | Read-only archive (no feature changes) |

## Reporting a Vulnerability

**Please do NOT open a public GitHub issue for unpatched security vulnerabilities.**

To report a potential security vulnerability (e.g., path-traversal issues, unsafe deserialization, secret exposure, injection risks, or dependency vulnerabilities):

1. Once this repository is hosted on GitHub, use **GitHub Private Vulnerability Reporting** (`Security` tab → `Report a vulnerability` / Security Advisories) so the report stays confidential until resolved.
2. If private vulnerability reporting is not yet enabled on the repository, contact the maintainer (`Prateek Pradhan`, GitHub: https://github.com/Prateek1000pro) to request a private disclosure channel before sharing exploit details.

## What to Include

- A clear description of the issue and affected file/component.
- Minimal steps to reproduce (or proof-of-concept without targeting live/external infrastructure).
- Expected impact and any suggested remediation.

## Responsible Disclosure Expectations

- Allow reasonable time for investigation and remediation before any public disclosure.
- Do not access, modify, or exfiltrate data that does not belong to you.
- Security fixes will be validated locally with regression tests before publication.

## Security Design Notes

- Production deployment mode (`VAE_LAB_ENV=production`) defaults `ENABLE_TRAINING=false` across the UI, CLI, and backend runner.
- Legacy Keras loading enforces `safe_mode=True`, NumPy loading enforces `allow_pickle=False`, and artifact registry paths enforce repository-root containment.
- Dependency vulnerability checks are configured in `.github/workflows/ci.yml` (`pip-audit -r requirements-pinned.txt --strict`) and run automatically once hosted on GitHub.
- Do not expose the Streamlit app publicly without an external authentication layer (reverse proxy or platform auth), as VAE LAB has no built-in user authentication.

## Temporary Accepted Vulnerability Exception

- **Advisory / CVE:** `GHSA-rr9w-vmjp-9cg9` / `CVE-2026-137940` (`medium`, CWE-190 leading to `SIGFPE`)
- **Affected Package & Version:** `Pillow==13.0.0` (pinned in `requirements-pinned.txt`; upstream vulnerable range: `<= 13.0.0`; no patched PyPI release currently available)
- **Status:** **NOT FIXED** — this vulnerability remains present in the installed `Pillow 13.0.0` binary and is **not** eliminated by the CI exception below.
- **Why Pillow Is Required:** Direct dependency for internal PNG grid export (`app/components/shared.py`) and required transitive dependency of both `streamlit==1.69.0` (`pillow<14,>=9.2.0`) and `matplotlib==3.11.2` (`pillow>=9`).
- **Affected Functionality:** `PIL.ImageMath` integer division/modulo (`DIV_I` / `MOD_I` over signed 32-bit mode-`"I"` images, such as crafted 32-bit signed TIFFs) lacks an `INT32_MIN` / `-1` overflow guard.
- **Application Usage Audit Evidence (Phase 4.4.12):**
  - The repository's sole direct Pillow import is `from PIL import Image` in `app/components/shared.py:16`, used exclusively inside `images_to_grid_png()` with 8-bit grayscale mode-`"L"` `uint8` arrays (`Image.new("L", ...)`, `Image.fromarray(..., mode="L")`, `resize(resample=Image.NEAREST)`, `save(buf, format="PNG")`).
  - Zero occurrences of `PIL.ImageMath`, `ImageMath.eval`, `ImageMath.lambda_eval`, `Image.open`, `TiffImagePlugin`, `.tif`/`.tiff` decoding, or `st.file_uploader` exist in `app/` or `src/`.
  - Zero `ImageMath` or `lambda_eval` references were found inside installed `streamlit`, `matplotlib`, `keras`, `tensorflow`, or `plotly`.
- **Why Current Workflows Do Not Expose It:** All rendered images originate from internal MNIST/VAE NumPy arrays in `uint8` mode `"L"`. There is no user-controlled image upload, TIFF decoding, or `ImageMath` evaluation path.
- **Temporary CI Exception:** `.github/workflows/ci.yml` passes `--ignore-vuln GHSA-rr9w-vmjp-9cg9` alongside `--strict` to `pip-audit -r requirements-pinned.txt`. No other advisory, CVE, or package is ignored, and `--strict` remains enforced for all other vulnerabilities. A targeted AST governance regression test (`tests/test_phase4_3_governance.py`) guards against introducing `ImageMath`, `Image.open`, or `st.file_uploader` into `app/` or `src/` without reassessment.
- **Reassessment Requirement:** Immediately reassess and remove `--ignore-vuln GHSA-rr9w-vmjp-9cg9` once a patched upstream Pillow release is published on PyPI and adopted in `requirements-pinned.txt`, or immediately if any image-upload, TIFF decoding, or `ImageMath` functionality is introduced.
