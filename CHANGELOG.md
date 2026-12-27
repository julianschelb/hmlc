# CHANGELOG

<!-- version list -->

## v0.2.0 (2026-12-27)

### Bug Fixes

- Accept the LLM engine as a keyword and keep unrelated retrieval neighbours
  ([`3b9213b`](https://github.com/julianschelb/hmlc/commit/3b9213b3d6d203292ea73cf537a9706db0b79cbb))

- Check devices, encoder revisions and reading limits before training
  ([`5349016`](https://github.com/julianschelb/hmlc/commit/5349016e59e70f05cb5ce8786d890ef9885f60ab))

- Keep a fitted model usable after a refused fit and reset tuning after training
  ([`9eb95af`](https://github.com/julianschelb/hmlc/commit/9eb95afc7cd136c1a8dd00b326acebfead52439f))

- Name a damaged metadata file of a saved model
  ([`850b222`](https://github.com/julianschelb/hmlc/commit/850b222769d586349973d8f2d5201c927034986d))

- Name a taxonomy file that is a folder or no UTF-8 text
  ([`3c6e03b`](https://github.com/julianschelb/hmlc/commit/3c6e03bae17a49f8b98a4ff7ad73d9f9681e14eb))

- Read RADAr label files from the model folder and match reused dev scores by text
  ([`ece7b05`](https://github.com/julianschelb/hmlc/commit/ece7b05af110f190447007d6b3c9bb652b155801))

- Read training documents in every form and compare bands on equal counts
  ([`4208ba0`](https://github.com/julianschelb/hmlc/commit/4208ba0b446e5496c953c1320917d0b1a2fd83c5))

- Refuse a taxonomy table that gives a node two parents
  ([`5201f99`](https://github.com/julianschelb/hmlc/commit/5201f9918505bdf704f2865e108c7fa25fbb26a2))

- Refuse non-finite scores and mark no difference on a single document
  ([`a812974`](https://github.com/julianschelb/hmlc/commit/a8129746131d57d5ed3ee688a822d6c2f95fa158))

- Say when a name does not load what it promises
  ([`2a8f23f`](https://github.com/julianschelb/hmlc/commit/2a8f23fbf2ea404009e08221b2deb9ec03f4c228))

- Share the taxonomy with loaded members and check save targets
  ([`3ea128f`](https://github.com/julianschelb/hmlc/commit/3ea128fd4c29e67a7cf38979c1f2847bd736b4c2))

- **cli**: Ask hmlc finetune for the documents it needs
  ([`1f0c021`](https://github.com/julianschelb/hmlc/commit/1f0c021c53ea4d51eb1ed9de8d73bf221eb274a5))

- **cli**: Refuse an unknown family and read labelled documents from any file name
  ([`35b31c0`](https://github.com/julianschelb/hmlc/commit/35b31c0954b30009470540d86ab27f0153fbcbb1))

### Chores

- Update the package summary and declare the package as typed
  ([`876cfe0`](https://github.com/julianschelb/hmlc/commit/876cfe0bfcddbb810c9d02c827adc5ec22b18845))

### Documentation

- Rewrite the guides around tasks with tested output
  ([`ba1bf92`](https://github.com/julianschelb/hmlc/commit/ba1bf928272782bc776b90d12d08e02bd679a7f1))

- Say what tune_threshold does for a combination and finish the new names
  ([`f593a88`](https://github.com/julianschelb/hmlc/commit/f593a88db8e30dc24f099540b3481677186d09af))

### Features

- Name the main steps load_model, finetune and tune_threshold
  ([`1a57e92`](https://github.com/julianschelb/hmlc/commit/1a57e921cd2ffc92dafba4cfe75de5a698d8ccaa))

- **cli**: Add --version, examples in the help and early checks of output paths
  ([`be168b7`](https://github.com/julianschelb/hmlc/commit/be168b71acb0274c4a8101528a73e7677bb48181))

### Refactoring

- Split training, fit, load and explanations into named steps
  ([`3d61fdd`](https://github.com/julianschelb/hmlc/commit/3d61fdd5cc68c494c53e561546beaf9747766cdd))

### Testing

- Run the docs, the examples and the public API as tests
  ([`269b931`](https://github.com/julianschelb/hmlc/commit/269b931fc432afbd45ad3d33eb202f9dc55770ae))


## v0.1.1 (2026-12-27)

### Bug Fixes

- Point PyPI to the renamed HMLC repository and documentation
  ([`580d51a`](https://github.com/julianschelb/hmlc/commit/580d51af5da12fe5ecaf44b28ec92d30b71990b6))

### Documentation

- Update repository links and installation instructions for HMLC
  ([`72b1205`](https://github.com/julianschelb/hmlc/commit/72b1205e7205d368171a344cd387313dc91a5bdb))


## v0.1.0 (2026-12-27)

- Initial Release
