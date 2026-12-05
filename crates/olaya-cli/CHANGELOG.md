# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.4](https://github.com/hushink/olaya/compare/olaya-cli-v0.2.3...olaya-cli-v0.2.4) - 2026-12-05

### Added

- *(cli)* replace clap with zora and upgrade shaul to 5.0

## [0.2.3](https://github.com/hushink/olaya/compare/olaya-cli-v0.2.2...olaya-cli-v0.2.3) - 2026-12-03

### Other

- update Cargo.lock dependencies

## [0.2.2](https://github.com/hushink/olaya/compare/olaya-cli-v0.2.1...olaya-cli-v0.2.2) - 2026-11-30

### Other

- update Cargo.lock dependencies

## [0.2.1](https://github.com/hushink/olaya/compare/olaya-cli-v0.2.0...olaya-cli-v0.2.1) - 2026-11-25

### Other

- *(deps)* upgrade shaul to 1.3.0

## [0.2.0](https://github.com/hushink/olaya/compare/olaya-cli-v0.1.8...olaya-cli-v0.2.0) - 2026-11-24

### Added

- *(cli)* expose security settings, catalog merge, and model purge

### Other

- document hardening, configuration, and purge behavior
- *(deps)* refresh shaul and dependency features

## [0.1.8](https://github.com/hushink/olaya/compare/olaya-cli-v0.1.7...olaya-cli-v0.1.8) - 2026-11-23

### Fixed

- *(storage)* keep cache and staging directories disposable

## [0.1.7](https://github.com/hushink/olaya/compare/olaya-cli-v0.1.6...olaya-cli-v0.1.7) - 2026-11-23

### Added

- *(cli)* centralize configuration and expand API docs

## [0.1.6](https://github.com/hushink/olaya/compare/olaya-cli-v0.1.5...olaya-cli-v0.1.6) - 2026-11-22

### Added

- *(cli)* initialize offline registry and feature-aware defaults

## [0.1.5](https://github.com/hushink/olaya/compare/olaya-cli-v0.1.4...olaya-cli-v0.1.5) - 2026-11-21

### Added

- *(cli)* add shared TOML configuration

### Fixed

- *(cli)* keep config path tests platform-neutral

## [0.1.4](https://github.com/hushink/olaya/compare/olaya-cli-v0.1.3...olaya-cli-v0.1.4) - 2026-11-21

### Fixed

- refresh download progress on one terminal line

## [0.1.3](https://github.com/hushink/olaya/compare/olaya-cli-v0.1.2...olaya-cli-v0.1.3) - 2026-11-21

### Other

- update Cargo.lock dependencies

## [0.1.2](https://github.com/hushink/olaya/compare/olaya-cli-v0.1.1...olaya-cli-v0.1.2) - 2026-11-21

### Added

- default Hugging Face downloads to hf-mirror.com

## [0.1.1](https://github.com/hushink/olaya/compare/olaya-cli-v0.1.0...olaya-cli-v0.1.1) - 2026-11-21

### Fixed

- *(cli)* group aliases in models list
- pull router targets and report download progress

### Other

- note MSVC cl.exe requirement for Windows CUDA builds

## [0.1.0](https://github.com/hushink/olaya/releases/tag/olaya-cli-v0.1.0) - 2026-11-21

### Added

- initial olaya runtime, server, CLI, and SDK

### Fixed

- *(ci)* avoid rustdoc output collision between olaya and olaya-cli
