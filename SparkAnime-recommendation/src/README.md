# Source layout

Every executable cell from the pre-V3 notebook has been extracted to a numbered Python file. The runner executes them in their original order with one shared namespace and one Spark session; individual phase files are not standalone executables. No notebook file is included. The only algorithm-independent change is portable configuration in P00. See `../docs/source_mapping.json` for exact provenance. Original phase documentation is in `../docs/phase_notes.md`.
