# Release checklist

[Manual](index.md) · [Italian workflow](release.it.md) · [Citation](citation.md)

Release operations are manual. The [test workflow](../.github/workflows/ci.yml)
builds candidate artifacts. It does not publish to a registry or create a release.

## 1. Freeze a candidate

- Review the [numerical conventions](method.md) with the method authors if possible, especially the forcing after Eq. (9), the order of the pseudocode branches and the initialization and box policies.
- Check the software author and ORCID in [CITATION.cff](../CITATION.cff) against the Zenodo record. Keep [BibTeX](../CITATION.bib), [NOTICE](../NOTICE) and [package metadata](../pyproject.toml) consistent.
- Run the [test suite](verification.md) from clean sources. In MATLAB run the tests and both examples. Rebuild the toolbox with `addpath('tools'); build_toolbox` and install it in a fresh session without the source path. Test `which cpso.minimize -all` and a small objective. The packaging script targets R2025b.
- Verify that CI passes on each advertised platform. Run the separate [consumer](../cpp/tests/consumer/CMakeLists.txt) against the installed headers. Check the [recorded experiment](experiment.md) after numerical changes.

## 2. Check documentation and packages

Maintainer tools use Python 3.11 or later and [Pandoc](https://pandoc.org/installing.html) 3.x.
From a clean checkout use an empty `dist` directory.

```bash
python -m pip install build twine pyyaml scipy
python tools/check.py
python tools/reference.py
python tools/manual.py
python -m build
python -m twine check --strict dist/*.whl dist/*.tar.gz
```

Open `site/index.html` locally. Review formulas, source links and mobile layout.
The site uses native MathML and contains copies of the linked examples and test data.
The generated directory is ignored by Git. To publish it, choose GitHub Actions
as the Pages source, then run [the Pages workflow](../.github/workflows/pages.yml)
manually on main. Check the resulting URL before advertising it.

## 3. Prepare the stable commit

Update [VERSION](../VERSION), [pyproject.toml](../pyproject.toml), CFF and BibTeX.
For the proposed stable release use `2.0.0` throughout. Remove the candidate
note from BibTeX, update the citation key, set the actual release date in CFF
and write the [changelog](../CHANGELOG.md). Check the README, migration notes
and verification status. Keep the original label on historical benchmark data.
Regenerate the manual and all packages. Validate the final commit through CI.

## 4. Archive and distribute

1. Connect the GitHub account to Zenodo and [enable the repository](https://help.zenodo.org/docs/vcs/enable-repository/) **before** publishing the intended release. This tree uses [CFF metadata](https://help.zenodo.org/docs/vcs/describe-software/) without a competing Zenodo JSON file.
2. On the verified commit create an annotated tag such as `v2.0.0`, verify the commit, and push that tag explicitly. Create a draft GitHub Release for that tag. Document breaking changes, numerical assumptions, verified platforms and known limits.
3. Download CI artifacts for the same commit, extract their wrappers, and collect the wheel, source distribution and tested toolbox. Use `git archive --format=zip --prefix=cpso-2.0.0/ -o dist/cpso-2.0.0.zip v2.0.0` for all sources including C++. Bundle the offline manual separately. In a clean asset directory run `shasum -a 256 *.zip *.whl *.tar.gz *.mltbx > SHA256SUMS` on macOS and verify with `shasum -a 256 -c SHA256SUMS`.
4. Attach the files, review the draft, then publish. Check the archived source, metadata and **version DOI** in Zenodo. Add that DOI to the release notes and citation guidance in a follow-up commit. Never move a published tag to insert a DOI. Update or remove the previous version DOI before the next release.
5. For Python, verify ownership of `myCPSO` and check for import-name conflicts. Rehearse on TestPyPI following the [Python packaging guide](https://packaging.python.org/en/latest/tutorials/packaging-projects/) before uploading the same validated artifacts to PyPI. The wheel remains usable directly.
6. Distribute the toolbox via GitHub. Review [MathWorks packaging and licensing options](https://www.mathworks.com/help/matlab/ref/matlab.addons.toolbox.toolboxoptions.html) before using File Exchange. The repository retains Apache-2.0. Do not silently add an alternative license to meet a portal requirement.

## References

[GitHub citations](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-citation-files) · [Zenodo archiving](https://help.zenodo.org/docs/vcs/archive-software/) · [MATLAB toolbox script](../tools/build_toolbox.m)
