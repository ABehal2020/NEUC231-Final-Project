# Table V · Dataset card

| Field | Description |
| --- | --- |
| Source | BCI Competition IV, dataset 4 (Miller and Schalk) |
| Participants | Three people with epilepsy undergoing clinical monitoring |
| Task | Cued finger flexion; 2 s of cue alternating with 2 s of rest, 30 cues per finger |
| ECoG channels (S1 / S2 / S3) | 62 / 48 / 64 |
| ECoG and glove | 1 kHz subdural ECoG, 0.15–200 Hz hardware passband; 25 Hz glove |
| Training duration in seconds (S1 / S2 / S3) | 400 / 400 / 400 |
| Held-out duration in seconds (S1 / S2 / S3) | 200 / 200 / 200 |
| Within-training split | Chronological 80/20 with a 1 s gap |
| Labels | Thumb, index, middle, ring and little in glove units; ring excluded from scoring |
| Recording quality | Training QC drops S1 channel 54 and S2 channels 20 and 37; a test channel in S3 develops an artifact near 140 s |
| Coverage | Electrode locations unavailable; open-loop, cued movements only |
