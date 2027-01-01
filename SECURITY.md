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
