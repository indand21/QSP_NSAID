# Second reading of published figures

These scripts made the second reading in `inputs/second_reading.csv` and the aceclofenac column of `inputs/hinz2003_plasma.csv`. The figure images are the publishers' and are not stored here. Download each figure from the article page at its displayed size and pass its path.

- `digitize.py ticks <image> <config.json>` lists the tick marks found beside the axes of each panel.
- `digitize.py read <image> <config.json> <overlay.png> <result.json>` calibrates the axes by regression through the tick positions in the configuration, locates each symbol at its nominal sampling time by correlation with a template of its shape, and writes an overlay for visual checking.
- `lee_read.py <image> <result.json> <overlay.png> go 70` reads the four colored series of Lee et al. 2007 Figure 2A. The time axis is calibrated from the nine ketorolac symbols and symbols mostly hidden behind another series are skipped.
- `khan_read.py <image> <x_first> <x_step> <y_zero_row> <units_per_px> <y_top> <result.json> <overlay.png> 15 17 15` reads the three series of Khan et al. 2002 Figures 2 and 3 (filled circle, triangle and square). It was run on crops of the article PDF pages rendered at 300 dpi, with `147 58.45 547 2.345 150` for Figure 2 and `180 57.1 541 4.970 30` for Figure 3.

The configurations hold the tick positions and symbol sizes used: `hinz2003_fig3_cd.json` and `hinz2003_fig3_a.json` (Hinz et al. 2003 Figure 3), `hinz2008_fig1.json` and `hinz2008_fig2.json` (Hinz et al. 2008 Figures 1 and 2). They apply to the 500-pixel-wide images served on the article pages on 9 December 2026.
