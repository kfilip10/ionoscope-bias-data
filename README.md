# ionoscope-bias-data

Monthly satellite code-bias table for the Ionoscope app.

- `sat_biases.json`: GPS and Galileo DSB(C1C−C5Q) and DSB(C1C−C5X) in ns. Each value is the median of the 7 most recent daily CAS multi-GNSS DCB solutions, plus the correction the app applies.
- `.github/workflows/update-sat-biases.yml`: runs at 06:17 UTC on the 6th of each month, or manually from the Actions tab.
- `scripts/build_bias_table.py`: downloads, parses, sanity-checks and writes the table. If any check fails it writes nothing, so a bad month never reaches the app.

**Sign convention:**
- `correction_ns = sign × dsb_ns`, and the app computes `corrected_delay = raw_delay − correction_ns − receiver_bias`.
- `sign` = −1 unless the `bias_sign` workflow input says otherwise. It was verified with `verify_bias.py sign` against field data.

**Source:** Chinese Academy of Sciences (CAS) multi-GNSS DCB product, https://data.bdsmart.cn/pub/product/bias/ (also archived at IGS data centers).
