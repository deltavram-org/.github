# Security Policy

## Supported Versions

Security fixes are applied to the latest minor release tag on `main` across `deltavram-org` repositories.

## Reporting a Vulnerability

Please report security issues privately using GitHub's **Security Advisories** ("Report a vulnerability") tab on the affected repository rather than opening a public issue.

## Artifact Integrity

- Release `.whl` packages are attached to immutable `v*` GitHub Releases with SHA-256 digests.
- `deltavram score` enforces SHA-256 verification of `.safetensors` model weights against `manifest.json` before allocating GPU VRAM.
