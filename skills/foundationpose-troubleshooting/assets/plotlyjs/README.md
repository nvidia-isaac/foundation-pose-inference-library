# Plotly.js report license notices

`THIRD_PARTY_NOTICES.txt` contains the Plotly.js 4.1.1 MIT license and collected
dependency licenses and attributions. The viewer embeds this text in every HTML
report and writes an identical accompanying text file. Existing notices in the
upstream JavaScript bundle remain intact. No JavaScript is vendored here.

`sources.json` records the supported JavaScript hash, notice-file hash, upstream
release inputs, and the source and integrity information for each dependency.
The supported bundle is the unmodified `plotly.min.js` shipped with Plotly.py
7.2.0; its bytes match the Plotly.js 4.1.1 upstream release. The viewer checks
both hashes before creating its output directory. Updating Plotly requires
refreshing these assets and reviewing the new dependency scope.

## Collection scope and provenance

The collection uses the upstream release's `package-lock.json` and package paths
in `dist/plotly.js`. It includes every non-development lockfile entry, every
package referenced by the bundle's module comments, and their dependency closure.
The resulting 280 lockfile entries resolve to 265 unique npm archives. Each archive
was verified against its lockfile integrity value before reading its license files.
No package lifecycle scripts or downloaded JavaScript were executed to collect them.

This is a conservative collection of dependency notices, including dependencies
of prebundled libraries and some packages that may not contribute runtime code.
It is not an exact shipped-code SBOM. The source URLs and hashes allow reviewers
to inspect the original release and archives independently.

License and notice files were copied from the archives. Four packages supply
the complete MIT text in a README license section; those sections are retained.
For 21 packages without a standalone full license text, the document preserves
the upstream license declaration, author metadata, and available source/README
attributions, followed by the declared license's permission and disclaimer text.
The MIT and ISC common paragraphs were copied from the upstream texts identified
in `sources.json`; Apache-2.0 uses the canonical license text. No missing copyright
holder or year was invented. These packages are listed explicitly in
`packages_without_standalone_license_text` for OSRB to assess this evidence and
request any further upstream clarification.

These third-party texts retain their original licenses. Their inclusion does not
establish OSRB approval of the dependency scope or the notice collection.

## Updating the assets

1. Obtain the exact upstream release's bundle, unminified bundle, lockfile, and
   license, and verify the bundle matches the pinned Python package.
2. Resolve the collection above against that lockfile. Download its package
   archives without running their code, and verify their recorded integrity.
3. Preserve upstream license/notice files and README license sections. Record
   declaration-only packages and their attributions for explicit review.
4. Rebuild the notice document and provenance manifest, including both hashes.
5. Run the viewer regression tests and generate a synthetic report. Verify that
   the embedded HTML notices and accompanying text are identical, then obtain
   the required dependency review and fresh NVSkills validation.
