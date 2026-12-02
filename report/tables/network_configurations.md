# Table I · Chosen network configurations

| Decoder | Window (bins) | Width | Dropout | Learning rate | Weight decay | λ | Parameters (S1) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GRU | 100 | 64 / 128 | 0.3 | 0.00116 | 0.000377 | 0.0 | 83,141 |
| FingerFlex | 64 | 32 | 0.2 | 0.000787 | 0.00154 | 1.0 | 426,245 |
| CNN+Transformer | 25 | 64 | 0.3 | 0.00188 | 0.000421 | 0.0 | 97,541 |
| MLP | 50 | 64 / 128 | 0.5 | 0.000914 | 0.00116 | 0.5 | 434,885 |
